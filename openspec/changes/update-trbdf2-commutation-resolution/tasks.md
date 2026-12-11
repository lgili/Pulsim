## 0. Evidence (this proposal; Python only)
- [x] 0.1 Read the controller and record the current behaviour with file:line (design.md,
  "Current behaviour").
- [x] 0.2 Emulate designs (a)–(d) post hoc on four circuits: the stateless ramp, `mos_l1`, the
  IGBT leg and the 48 V buck (`probes/designs.py`). Locate the leg's difficulty
  (`probes/leg_resolution.py`). Estimate the cost on the goldens and ll08/ll12/ll14
  (`probes/cost.py`). Check the other device kinds (`probes/kinds.py`, `probes/buck_check.py`).

## 1. Implementation (C++ line)
- [x] 1.1 Measure before changing the step: add the deviation max_j |x_g − chord|/S_j as a
  stats-only trace on `trbdf2` (no reject). Run it on the nine golden cases, ll08/ll12/ll14 and
  the four probe circuits.
  - Report the steps where it exceeds 1e-3, split by why: the stage sits on a stiff mode
    (x_g on the opposite side of both ends) or on a real bend.
  - Done when the table is in design.md. If stiff-mode exceedances appear on any golden
    circuit, decide there between the W⁻¹ filter of `tb_error` (`:4884`–`:4914`) and excluding
    those rows, and record which one was chosen.
- [x] 1.2 Add `interp_tol` (default 1e-3, 0 = off) to `TrBdf2Options` and `sim/options.hpp`,
  and add `n_interp_rejects` to the stats. Bind both in Python.
- [x] 1.3 Implement the test in `tb_error` after the truncation estimate.
  - S_j is the running maximum |value| per kind (node voltages or branch currents). It is
    updated on accept only.
  - The test is skipped on SDIRK restart steps.
  - A failure rejects with the elementary controller's reject factor applied to the ratio
    deviation/(τ·S). The truncation error still sets the accept factor.
  - Add a floor of 10× the Newton tolerance on the deviation for Newton circuits.
- [x] 1.4 Re-measure the "Cost" and design tables of design.md on the engine itself (accepted
  steps, energies). Done when every acceptance number below holds, or the trigger has been
  narrowed with a reason recorded.

## 2. Tests (each with its oracle and band)
Every band below is ≥ 10× the spread measured under fuzz seeds 0..20
(`/Users/lgili/pulsim_wt/tools/fuzzplug.py`). Each test runs in under 10 s. Each is shown
failing once with `interp_tol=0`.

- [x] 2.1 `test_trbdf2_commutation_resolution.py::test_igbt_leg_switching_energies`
  - Oracle: `trbdf2` at dt 0.2 ns, recorded once as constants: 14.988 / 15.583 / 1385.61 µJ.
    The 0.5 ns cap is within 0.23 % / 0.48 % of it, and the error falls ~4× per halving.
  - Bands: 2 % on the edges, 0.5 % on the whole run. Predicted error 0.52 / 0.48 / 0.05 %, so
    the bands are ≥ 4× the predicted error and leave the reference's own error inside.
- [x] 2.2 `...::test_buck_capacitance_free_switch_node`
  - Oracle: pwl at 0.1 ns, recorded as constants: 2.7737 / 1.1440 / 2.0315 / 129.42 µJ. The
    `trbdf2` 0.1 ns reference agrees within 0.38 %.
  - Bands: 2 % per edge, 0.5 % over the last five periods. Predicted ≤ 0.26 %.
- [x] 2.3 `...::test_stateless_gate_ramp`
  - Oracle: 10.777 / 10.777 µJ (pwl dt 1 ns and `trbdf2` dt 1 ns agree).
  - Band: 1 %. Predicted 0.04 / 0.09 %.
- [x] 2.4 `...::test_step_count_on_resolved_circuits`
  - For each of the nine golden cases and ll08/ll12/ll14: accepted steps ≤ 1.3× the count
    recorded at this change's base, stored in the test with the base commit.
  - Predicted ≤ 1.11×.
- [x] 2.5 `...::test_off_switch_is_bit_identical`: `interp_tol=0` matches the base engine on
  two golden cases, by digest (`benchmarks/tools/trbdf2_identity.py`).
- [x] 2.6 Run the full suite. Re-read every ratchet that moved:
  - the bytecode ceiling in `test_simulate_overhead.py`;
  - the trbdf2 goldens;
  - `benchmarks/manifests/*` step and rejection counts.

  None is raised. A ratchet that would have to be raised narrows the trigger, or goes to the
  owner with the numbers.
  - Done 2026-12-11 except one: the counter gate's `diode_bridge_rectifier / trbdf2`
    (frozen 1144 / 20 / 2522 accepted / rejected / solves, slack 1.02) reads 1253 / 39 / 2756,
    with the bridge 12× closer to a fine run (design.md, "On the engine"). Not re-frozen: the
    owner's call. Bytecode ceilings hold (pwl 2879 / 2890, trbdf2 3724 / 3760, no-dt 3752 / 3760);
    `perf_counters.yaml`, `test_simulation_object.py`, v2_triage and
    `max_timestep_rejections` hold. Re-pinned with their derivations: the PWM2 adapter cell
    (1025 / 2033 → 1026 / 2035 steps / solves), and three tests whose subject is not the step
    (a right-limit contrast and an island twin now compared at `interp_tol=0`; a lossless
    winding's round-off power; the clamp's legacy/lcp grid parity, 4.43e-6 V measured).

## 3. Docs
- [x] 3.1 `simulate` docstring and `docs/api-reference.md`: `interp_tol`, what it tests, its
  default, the off switch and `n_interp_rejects`.
- [x] 3.2 `docs/known-limitations.md`: remove the row on per-edge switching energies at an
  algebraic switch node on `trbdf2`, which was added by `update-3.0-follow-ups` 13.15.
- [x] 3.3 Re-measure `benchmarks/TRBDF2_STEP_CAP_EVIDENCE.md` and the trbdf2 rows of
  `RELEASE_GOLDEN_DIFF.md`. (Regenerated the first: opaque gate 2,357 → 2,524 accepted,
  declared 1,594 → 1,763, v(out) unchanged to 8 digits. The second's four trbdf2-truth rows
  read the same to their three printed digits: not regenerated.)

## 4. CHANGELOG
- [x] 4.1 Add an Unreleased entry: the new acceptance test, its default, the measured energy
  errors before and after on the leg and the buck, and the step-count change on the goldens.

## 5. Close-out
- [x] 5.1 Tick `update-3.0-follow-ups` 13.15 and 13.16 against tests 2.1–2.3.

## 6. Review findings (2026-12-11e)
- [x] 6.1 The test's step floor followed the period (`1e-7·1000·h_max`, 50 ns at a 10 ms
  period, above a 20 ns gate ramp: the test was inert, −3.1 % / +4.0 % per edge). The floor
  is now `min(1e-4·h_max, 1e-2·r)`, `r` the shortest pulse-source rise or fall: −0.25 % /
  −0.02 % on that edge pair (`test_ramp_floor_at_a_10_ms_period`); the 1 ms period +0.61 % /
  +1.98 % (was +0.13 % / +4.02 % on the same references). Docstring and CHANGELOG state it.
- [x] 6.2 One scale per kind let an independent rail blunt a small stage (1.2 V buck beside a
  400 V rail: +3.90 %, test off −0.43 %). The scale is now per connected part of the circuit
  without ground (a transmission line's ports and a transformer's windings joined), node
  voltages and branch currents apart, floored at 1e-3 of the kind's: +0.27 % / −0.01 %, the
  same rows with and without the rail (`test_an_independent_rail_does_not_set_the_scale`).
  Tried and dropped: per unknown (chased a floating bridge's common-mode round-off to 0.24 V,
  1.47–1.74× the steps on `rlc1502`); per node's neighbours (the same cost on `rlc1502`, from
  the branch currents); parts not joined across a line (its far end took 2.3× the steps and
  failed the matched-line reject test). The six-junction VSI: 382 rejects, junction
  temperatures within 1.2e-5 K of a 50 ns run; its bound 810 → 764. ll13: 1522 steps, error
  4.497e-10 as before. The megavolt / ll13 set (40 circuits × 3 tolerances, one with no
  reference): p99 and mean error never worse by more than 10 % than at `interp_tol=0`;
  mean better by more than 10 % on 26, p99 on 3; rows +0.3 %.
- [x] 6.3 Cost in time, median of 5, in `docs/solvers.md`. `diode_rectifier`'s 2.57× steps:
  the test holds its 50 kHz sine's chord sag at the stage point to 1e-3 at every step, not
  only at turn-ons; justified there (node rms error 10× lower), `interp_tol=0` named.
- [x] 6.4 `n_interp_standdowns` (+ `_jump`, `_floor`, `_newton`) in `_trbdf2_stats`. The
  Newton stand-down fired 0 times on the leg, the buck, the ramp, `mos_l1`, the goldens,
  ll08/ll12–ll16 and the megavolt / ll13 set: no over-reach seen, not restricted.
- [x] 6.5 Re-pins: the KCL docstring of `test_probe_rows_keep_kcl_by_default` now states the
  ordinary rows' residue (∝ 1/h, 5.4e-9 A at 1.4e-10 s); the clamp parity stays 4.5e-5: with
  the test's absolute floor raised 10–1000× `atol` (no rejects) the two selections' grids
  still differ and the parity read 2.1e-4 .. 3.7e-4 V, so the 1e-7 was grid identity.
- [x] 6.6 Wording: the leg's worst edge is +0.34 % (off edge) against an independent `pwl`
  reference, +0.18 % against `trbdf2` at 0.2 ns; the off-switch digest covers two goldens on
  macOS.
