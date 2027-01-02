## ADDED Requirements

### Requirement: Impulse Charge Readings Agree Across Engines

Every engine that runs a circuit SHALL write a re-initialisation record at an instant where
charge moves through an ideal switch or an ideal diode in zero time because a capacitor loop
closes, naming the same devices with the same charges as the other engines. `res.integral` /
`res.avg` of those devices' currents SHALL agree across `pwl`, `trbdf2` and `dsed` within the
engines' integration accuracy. No engine SHALL store the transfer as a sample of the device
current. This holds at `t_start` as well as at a gate edge. A voltage source's current integral SHALL
exclude the charge the source delivers in zero time on every engine, and the documentation
SHALL say so.

#### Scenario: A gate closes a capacitor loop
- **GIVEN** a 1 µF capacitor at 10 V, an ideal switch and a 1 µF capacitor at 4 V in a loop
- **WHEN** the switch closes during the run on `pwl`, on `trbdf2` and on `dsed`
- **THEN** each result has a `capacitor_loop` record at the gate instant with the switch and a
  charge of 3e-6 C, and the three integrals of the switch current agree to 1e-6 relative

#### Scenario: A source starts across an uncharged capacitor
- **GIVEN** a buck converter whose 10 µF input capacitor has no declared `ic` across a 24 V
  source
- **WHEN** it runs on `trbdf2` and on `pwl`
- **THEN** `res.integral('v(in)*i(Vin)')` agrees to 2e-5 relative, a `capacitor_loop` record
  at `t_start` names the source, and no stored sample of `i(Vin)` exceeds the converter's
  regular peak current

#### Scenario: An ideal diode closes a loop at the start
- **GIVEN** a 1 µF capacitor at 10 V, an ideal diode and a 1 µF capacitor at 0 V in a loop
- **WHEN** it runs on `trbdf2`, on `pwl` and on `dsed`
- **THEN** each result has a `capacitor_loop` record at `t_start` with the diode and 5e-6 C,
  and the three integrals of the diode current agree to 1e-6 relative
