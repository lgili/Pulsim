## ADDED Requirements

### Requirement: Results carry units
`SimulationResult` SHALL provide `unit(probe)` on every engine configuration: `v(node)` and `v(a,b)` return the node's domain across unit (V, degC, rad/s, rad, A on a magnetic pin), `i(dev)` the through unit of the device's domain (A electrical, W thermal, N·m mechanical rotational, V magnetic flux rate), `p(dev)` W, and a state name its state unit. A two-node probe across different domains or a probe expression of several readings SHALL raise `ValueError` naming it. Reading units SHALL NOT change any number.

#### Scenario: Thermal and machine probes
- **WHEN** a run contains a thermal node `tj` and a PMSM speed node `w`
- **THEN** `res.unit("v(tj)")` reads `degC`, `res.unit("v(w)")` reads `rad/s` and `res.unit("i(R1)")` of an electrical resistor reads `A`

#### Scenario: Same unit on every engine
- **WHEN** the same circuit runs on `pwl`, `trbdf2`, `trbdf2` with `integrator="esdirk43"` and `dsed`
- **THEN** `res.unit` returns the same string for every probe on all four results

#### Scenario: Ambiguous probe refused
- **WHEN** a user asks `res.unit("v(tj,out)")` across a thermal and an electrical node
- **THEN** it raises `ValueError` naming both nodes and their domains

### Requirement: Loss summaries and event views name their units
`device_loss_summary` entries SHALL carry a `units` map giving the unit of each numeric key (W for powers, J for energies, A for currents, C for charges), and the members of `commutation_events` and `reinit_records` that hold a physical value SHALL carry its unit.

#### Scenario: Loss summary units
- **WHEN** a user reads `device_loss_summary(builder, res)` for a buck converter
- **THEN** each entry's `units["P_avg"]` reads `W` and every numeric key of the entry has a unit
