# Tasks — add-induction-motor-squirrel-cage

> Status (Phase 2.1 — v1.5.0): **Python AND C++ paths complete**.
> The C++ BlockChain adapter at
> `motor_adapters.hpp::add_induction_motor_to_chain` mirrors the existing
> PMSM / BLDC pattern (header-only, captures live Mechanical + 2-state
> rotor flux in shared_ptr, writes back-EMF via ctx.b_extra). Validated
> against the Python observer to < 5% RMS error over a 4 kW DOL start.

## 1. Kernel C++ — done (header-only BlockChain adapter pattern)

- [x] 1.1 Added `add_induction_motor_to_chain` in
      `core/include/pulsim/motors/motor_adapters.hpp` (header-only,
      mirrors `add_three_phase_motor_to_chain`). 5-state Krause
      stationary-αβ model.
- [x] 1.2 Stamped via the existing per-phase Rs + σ·Ls + dummy-source
      pattern (user calls Python `pulsim.add_induction_motor` to build
      the branches; the C++ adapter resolves indices).
- [x] 1.3 Parameters passed positionally (matching existing motor
      adapter convention); `im_parameters_from_nameplate` provides a
      4-pole 4 kW 50 Hz reference set.
- [x] 1.4 Mechanical coupling via the shared `Mechanical` struct (same
      as PMSM/BLDC/DC).
- [x] 1.5 Output channels: `omega`, `theta`, `psi_alpha`, `psi_beta`,
      `torque`, `slip` (all optional via empty-string fallback).
- [x] 1.6 Integration test
      `python/tests/test_induction_motor_cpp_adapter.py` — compares the
      C++ adapter vs the Python observer on a 4 kW DOL start at 25 Hz.
      ω_m / |ψ_r| / T_em agree to < 5% RMS over 100 ms.
      Pure-C++ GoogleTest deferred (the BlockChain doesn't have C++
      tests for any of the other motor adapters either; Python
      integration is the established pattern).

## 2. Python bindings + helpers

- [x] 2.1 No new pybind binding needed — the Python `make_induction_motor_observer` wires through the existing `step_observer` / `b_extra_fn` callbacks already exposed by the kernel.
- [x] 2.2 Extend `python/pulsim/motors.py`: `InductionMotor` dataclass, `add_induction_motor`, `make_induction_motor_observer`, `im_parameters_from_nameplate`.
- [x] 2.3 Re-export from `python/pulsim/__init__.py` (`__all__` entries).
- [x] 2.4 pytest covering nameplate helper, DOL smoke run, no-load acceleration, locked-rotor input impedance — all 4 pass locally (`python/tests/test_induction_motor.py`).

## 3. YAML support — deferred

- [x] 3.1 Extend the YAML parser for `device_type: induction_motor`.
  (Reconciled 2026-11: core/include/pulsim/yaml/loader.hpp, type
  induction_motor (1.5.0, PR #54).)
- [x] 3.2 Schema validation + descriptive error when required fields missing.
  (Reconciled 2026-11: the loader names the missing field;
  test_yaml_composite_devices.py covers bad leakage and missing
  phase_nodes.)
- [x] 3.3 Round-trip test: YAML → builder → simulate → expected steady-state.
  (Reconciled 2026-11:
  test_yaml_chain_wiring.py::test_yaml_chain_wires_induction_motor_end_to_end
  simulates the YAML plant.)

## 4. Examples

- [x] 4.1 `examples/scripts/run_im_direct_online_start.py` — DOL start at 400 V / 50 Hz, plots stator current / rotor flux / torque / speed. Validated locally: motor reaches synchronous speed (1500 rpm) at 0 % slip with no load in 1.5 s sim time / 0.2 s wall.
- [x] 4.2 `examples/yaml/induction_motor_dol.yaml` — equivalent YAML showcase (deferred with task 3).
  (Reconciled 2026-11: shipped as examples/induction_motor_dol.yaml in
  8fb792cf; p.load_yaml_file returns a LoadedCircuit with the
  IM_Rs_a / IM_E_a branches.)
- [x] 4.3 `examples/scripts/run_im_ifoc_closed_loop.py` — indirect FOC with torque-step response using `MixedDomainBlockChain` (deferred for the sensorless-observer change which depends on it).
  (Reconciled 2026-11: the script exists, but it runs at T_load = 0
  with no torque step and does not use MixedDomainBlockChain.) In scope for the coming release (decided 2026-11-29, DECISIONS 1).
  (Done 2026-11-30: the controller is a `MixedDomainBlockChain` (Clarke, Park, PI + dq
  decoupling, inverse Park, inverse Clarke; the encoder is its one Python block);
  magnetise at i_d = 8 A, torque step i_q 0 -> 6 A at 400 ms. Measured: T_em 10-90 %
  rise 3.05 ms, 90 % at 3.30 ms after the step (one electrical cycle there: 646 ms),
  |psi_r| within 0.66 % after the step, steady i_d / i_q / T_em 8.000 / 6.000 A /
  11.659 Nm; pinned in `test_examples_claims.py` (CI job with PULSIM_RUN_EXAMPLES=1).
  Not the spec scenario's full text: it steps i_q to rated, this to 6 A (46 % of the
  25.5 Nm rated torque), and at standstill its one-electrical-cycle bound is loose.)

## 5. Docs — deferred to v1.5.0 final

- [x] 5.1 New page `docs/v2/motors-induction.md` covering model equations, parameter identification recipe, IFOC tuning.
  (Reconciled 2026-11: docs/motors-induction.md.)
- [x] 5.2 Link from the motors index page; cross-reference PMSM page. (There is no motors index or PMSM page: `docs/motors-induction.md` and `docs/motors-sensorless.md` "See also" name the MNA-native PMSM / BLDC / induction machines and their YAML types.)

## 6. Validation + release

- [x] 6.1 Run `openspec validate add-induction-motor-squirrel-cage --strict` after every spec edit — clean.
- [x] 6.2 pytest passes locally (4/4). Full cross-platform CI pending the PR.
- [x] 6.3 Update `__version__` minor bump to 1.5.0 (motor library extension is a feature add, not a patch).
  (Reconciled 2026-11: done; the version is 2.0.0 now.)
- [x] 6.4 PR + merge + tag + publish.
  (Reconciled 2026-11: merged in PR #52 and released with v1.6.0; no
  v1.5.0 tag exists.)
- [x] 6.5 Archive the change after deployment: `openspec archive add-induction-motor-squirrel-cage --yes`.
