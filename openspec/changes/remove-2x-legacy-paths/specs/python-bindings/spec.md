## ADDED Requirements

### Requirement: 2.x Legacy Values And Deprecated Entry Points Are Removed
From the major release after 3.0, `simulate()`, the builder and the raw bindings SHALL NOT
accept the 2.x values and deprecated entry points that 3.0 kept for one release:
`control_tick='label'`, `device_path='legacy'`, `integrator='rk45'` / `'bdf2'` on the exact
engine, `max_newton_iterations=0`, `enable_nonlinear_refresh`, the four `CircuitBuilder.update_*`
methods, the event queue's legacy inputs, `run_transient_bdf1`, the dead integrators, and the
snapshot views with the legacy pickle reader. No removed name SHALL be accepted silently. Each
fails as follows:
- a removed value of a `simulate()` option, and a removed `simulate()` keyword (kept in the
  signature as a refusing name for this major release), SHALL raise `OptionsError` naming the
  value or keyword and its replacement;
- a removed builder method or raw binding SHALL be absent (`AttributeError`), and a removed raw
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

#### Scenario: A removed builder method is gone
- **WHEN** a script calls `CircuitBuilder.update_resistor_R`
- **THEN** it raises `AttributeError`, and the CHANGELOG entry and migration note of the release
  name `with_value` / `set_value` as the replacement
