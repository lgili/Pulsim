## ADDED Requirements

### Requirement: Variable-step event limits

On `engine='trbdf2'` (both integrators) with `simulate(edge_limits=True)` the result SHALL record, at every gate edge and
every source corner the engine restarts at, and at every diode commutation it locates, the
event's stored row (its left limit) and its right limit in `right_limit_index` /
`right_limit_states` / `right_limit_switch_states`. The right limit SHALL hold the
capacitor and inductor states of the event instant and the other unknowns solved in the
post-event mode at that instant. Recording it SHALL NOT change the stored `times` or
`states`. Every stored row that is no step's end (a post-edge or post-event probe row)
SHALL be marked in `probe_rows`; `probe_rows` SHALL be all False on `pwl` and `dsed`.
`edge_limits` SHALL default to False (`None`): the records before this change (no right limit
at a gate edge of a circuit without a stateful device, a start settle or a chatter break),
until the derived readings it moves agree with `engine='dsed'`. It SHALL be refused by name
on the other engines.

#### Scenario: Linear gate edge
- **GIVEN** 20 V, 10 ohm and an ideal switch to ground that opens at 2.5e-4 s
- **WHEN** it runs on `trbdf2` with `edge_limits=True`
- **THEN** the row at 2.5e-4 s reads v(a) = 0 and its right limit reads v(a) = 20 V
- **AND** `with_event_limits(res)` shows both, the right limit one ulp after the edge
- **AND** the post-edge probe row is marked in `probe_rows`

#### Scenario: Ring after an edge on a long run
- **GIVEN** a switch that opens at 0.5 s of a 1 s run into L = 1 uH, Rs = 10 ohm, C = 100 pF
- **WHEN** it runs on `trbdf2` with `edge_limits=True`
- **THEN** the right limit's v(a) equals i_L (Rs + R_on) at the edge to 1e-9 relative

#### Scenario: Agreement with the exact engine
- **GIVEN** an ideal switch into RC, RL, an RLC ring, a buck in CCM and DCM, and an H bridge
- **WHEN** each runs on `trbdf2` with `edge_limits=True` and on `dsed` with the same switch schedule
- **THEN** every gate edge has a right limit on both, equal to 1e-6 of each column's peak
  at `rtol=1e-10`

#### Scenario: Default off, opt-in
- **GIVEN** the linear gate edge above
- **WHEN** it runs on `trbdf2` with the default options
- **THEN** the result stores no right limit at the edge and its `times`, `states`, right
  limits, `res.avg` / `res.rms` / `res.minmax` and loss summary are bit-identical to a run
  with `edge_limits=False`
- **AND** with `edge_limits=True` the right limit is stored and the `times` and `states`
  are those of the default run
