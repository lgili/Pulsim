## ADDED Requirements

### Requirement: 2.x Legacy Values And Deprecated Entry Points Are Removed
From the major release after 3.0, `simulate()`, the builder and the raw bindings SHALL NOT
accept the 2.x values and deprecated entry points that 3.0 kept for one release:
`control_tick='label'`, `device_path='legacy'`, `integrator='rk45'` / `'bdf2'` on the exact
engine, `max_newton_iterations=0`, `enable_nonlinear_refresh`, the four `CircuitBuilder.update_*`
methods, the event queue's legacy inputs, `run_transient_bdf1`, the dead integrators, the
snapshot views with the legacy pickle reader, `run_harmonic_balance`, `run_periodic_shooting`,
`make_thyristor_switch_fn`, `BlockChain.add_thyristor`, and the DC, BLDC and induction-motor
observers (`add_dc_motor`, `make_dc_motor_observer`, `add_bldc`, `make_bldc_observer`,
`add_induction_motor`, `make_induction_motor_observer`). In the same release `add_igbt` called
without `reverse_blocking` SHALL build the reverse-blocking IGBT (`reverse_blocking=True`) and
SHALL NOT warn. No removed name SHALL be accepted silently. Each
fails as follows:
- a removed value of a `simulate()` option, and a removed `simulate()` keyword (kept in the
  signature as a refusing name for this major release), SHALL raise `OptionsError` naming the
  value or keyword and its replacement;
- a removed builder method, raw binding or Python function SHALL be absent (`AttributeError`), and a removed raw
  driver parameter SHALL be refused by the binding (`TypeError`); a removed Python module
  (`pulsim.integrators`, `pulsim.adaptive`) SHALL fail to import (`ImportError`); for each, the
  release's CHANGELOG entry and migration note SHALL name the replacement;
- a pickle that only the legacy reader could read SHALL raise an error naming the legacy
  format, not return a snapshot.

#### Scenario: A removed option value is refused by name
- **WHEN** `simulate(b, t_end, dt, control_tick='label')` or
  `simulate(b, t_end, dt, device_path='legacy')` is called
- **THEN** `OptionsError` is raised that names the value and the 3.0 replacement, and no result
  is returned

#### Scenario: A removed exact-engine integrator is refused
- **WHEN** `simulate(b, t_end, engine='exact', integrator='rk45')` is called
- **THEN** `OptionsError` is raised that names `integrator='rk45'` and says to leave `integrator`
  unset

#### Scenario: A removed simulate keyword is refused by name
- **WHEN** `simulate(b, t_end, dt, enable_nonlinear_refresh=True)` is called
- **THEN** `OptionsError` is raised that names `enable_nonlinear_refresh` and says the kernel
  stamps every Newton device itself

#### Scenario: An IGBT without reverse_blocking blocks reverse current
- **WHEN** `b.add_igbt("Q1", "c", "e", ...)` is called without `reverse_blocking` and the run
  drives the emitter above the collector with the gate on
- **THEN** no warning is raised and the IGBT carries no reverse current

#### Scenario: A removed builder method is gone
- **WHEN** a script calls `CircuitBuilder.update_resistor_R`
- **THEN** it raises `AttributeError`, and the CHANGELOG entry and migration note of the release
  name `with_value` / `set_value` as the replacement
