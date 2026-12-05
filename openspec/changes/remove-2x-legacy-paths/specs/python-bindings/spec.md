## ADDED Requirements

### Requirement: 2.x Legacy Values And Deprecated Entry Points Are Removed
From the major release after 3.0, `simulate()` and the builder SHALL NOT accept the 2.x values
and deprecated entry points that 3.0 kept for one release: `control_tick='label'`,
`device_path='legacy'`, `integrator='rk45'` / `'bdf2'` on the exact engine,
`enable_nonlinear_refresh`, the four `CircuitBuilder.update_*` methods, and the event queue's
legacy inputs. Passing a removed value or keyword SHALL raise an error that names it and its
replacement; no removed value SHALL be accepted silently.

#### Scenario: A removed option value is refused by name
- **WHEN** `simulate(b, t_end, dt, control_tick='label')` or
  `simulate(b, t_end, dt, device_path='legacy')` is called
- **THEN** an error is raised that names the value and the 3.0 replacement, and no result is
  returned

#### Scenario: A removed exact-engine integrator is refused
- **WHEN** `simulate(b, t_end, engine='exact', integrator='rk45')` is called
- **THEN** an error is raised that names `integrator='rk45'` and says to leave `integrator`
  unset

#### Scenario: A removed builder method is gone
- **WHEN** a script calls `CircuitBuilder.update_resistor_R`
- **THEN** it fails, and the CHANGELOG entry of the release names `with_value` / `set_value` as
  the replacement
