## ADDED Requirements

### Requirement: Explicit per-variable nominal declaration
The system SHALL let the user declare a nominal magnitude on a node (in its across unit) or on a device's state branch (inductor or winding current, core flux, temperature node, speed state) with `CircuitBuilder.set_nominal(name, value, *, through=None)` and with a `nominal:` YAML key, and SHALL read it back with `Circuit.nominal_of(name)`. A nominal SHALL be finite and positive; a name without a state SHALL be refused by name. The system SHALL NOT derive or apply a nominal on its own; `pulsim.suggest_nominals(builder)` SHALL return a proposal with a reason per entry and apply nothing.

#### Scenario: Declared nominal round-trips
- **WHEN** a user calls `set_nominal("out", 400.0)` and `set_nominal("L1", 20.0)`, emits the circuit to YAML and reads it back
- **THEN** `nominal_of("out")` reads 400.0 and `nominal_of("L1")` reads 20.0 on the reloaded circuit

#### Scenario: Invalid declarations are refused by name
- **WHEN** a user declares a nominal of 0, a negative or a non-finite value, or names a resistor
- **THEN** the call raises `ValueError` naming the entry and the reason

#### Scenario: The suggester applies nothing
- **WHEN** a user calls `pulsim.suggest_nominals(builder)`
- **THEN** it returns `{name: (value, reason)}` and `nominal_of` still reads `None` for every entry

### Requirement: Undeclared path is bit-identical
With no nominal declared, the system SHALL produce every stored row, every reading and every `value_hash` bit-identical to the release without this capability, on every engine configuration.

#### Scenario: Reference set unchanged
- **WHEN** the 114 reference circuits run on `pwl`, `trbdf2`, `trbdf2` with `integrator="esdirk43"` and `dsed` with no nominal declared
- **THEN** every stored row and reading equals the base build's bit for bit and every `value_hash` is unchanged

### Requirement: Tolerances and thresholds scale with declared nominals
When nominals are declared, the system SHALL express each absolute tolerance, threshold, band and floor that measures a variable as its literal times that variable's nominal (residual rows: the row nominal), as inventoried in the change design: local-error and output tolerances per state, LU pivot and weak-conductance tests on the nominal-scaled matrix, Newton update and residual tests per unknown and per row at the transient call sites, and commutation, hold and restart bands. The DC operating-point cascade's Newton test SHALL stay absolute. Each Newton, line-search or step-acceptance change SHALL be enabled at its own call site and only when nominals are declared.

#### Scenario: High-impedance circuit no longer refused
- **WHEN** the 1e4 Ω light-load diode bridge is scaled to impedance ×1e6 (g_off 1e-15 S) with node and branch nominals declared and run on each engine
- **THEN** every engine completes and takes 10 of 10 recharges, as at impedance ×1

#### Scenario: Microvolt-level circuit reads as the volt-level one
- **WHEN** the halfwave rectifier runs on `trbdf2` at 100 µV source level with nominals declared
- **THEN** its per-unit diode loss is within 1e-5 of the 100 V run's

#### Scenario: DC cascade keeps its absolute test
- **WHEN** the circuit whose DC cascade once stopped at a spurious root 10.7 V off runs with nominals declared
- **THEN** the DC point is the physical root

### Requirement: Scale-invariance acceptance battery
The system SHALL ship a test battery that runs the same circuits at impedance levels {1e-3, 1, 1e6} and voltage levels {1e-6, 1, 1e4} with nominals declared on all four engine configurations and asserts that per-unit readings agree with the base level within twice the base level's distance to the exact engine (at least 1e-9 relative, at least 1e-6 where round-off decides) and that step counts agree within 5 %. Cells failing on a given build SHALL be recorded as non-strict expected failures with their measured values.

#### Scenario: Battery records today's failures
- **WHEN** the battery runs on the build before the engine phases
- **THEN** the refused high-impedance cells and the microvolt trbdf2 cell are non-strict expected failures carrying their measured values, and every other cell passes
