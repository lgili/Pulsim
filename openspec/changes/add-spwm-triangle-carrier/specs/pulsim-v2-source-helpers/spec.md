## ADDED Requirements

### Requirement: SPWM carrier shape

`make_spwm_pair_fn` and `make_three_phase_spwm_fn` SHALL accept a `carrier` choice,
`"sawtooth"` (the default, trailing-edge modulation: HS on for u < duty - d, LS on for
duty <= u < 1 - d, with u the position in the carrier period and d = dead_time / period)
or `"triangle"` (centre-aligned: HS nominally on for |u - 1/2| < duty/2, with the dead
time carved d/2 each side of both edges). Any other value SHALL be refused. The default
SHALL produce the same masks and edges as before the option existed. `next_edge_after`
SHALL report every crossing of the chosen carrier.

#### Scenario: Triangle edges at zero modulation

- **GIVEN** `make_spwm_pair_fn` with carrier = 10 kHz, M = 0, dead_time = 1 µs and `carrier="triangle"`
- **WHEN** `next_edge_after` is followed from t = 0
- **THEN** the state changes at (k + 0.245)·T, (k + 0.255)·T, (k + 0.745)·T and (k + 0.755)·T
- **AND** HS is on between the middle two, LS outside the outer two, both off between

#### Scenario: Centre-aligned carrier balances the freewheel diodes

- **GIVEN** a 3-phase VSI at 400 V, M = 0.8, 10 kHz, 1 µs dead time, 10 Ω + 5 mH star load
- **WHEN** it runs with `carrier="triangle"`
- **THEN** each phase's low/high diode loss ratio over 20..60 ms SHALL be 1.000 ± 0.003
- **AND** with the default sawtooth it SHALL be 1.083 ± 0.005

#### Scenario: Unknown carrier refused

- **WHEN** a helper is called with `carrier="centre"`
- **THEN** it SHALL raise `ValueError` naming the accepted values
