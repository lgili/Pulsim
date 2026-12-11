## ADDED Requirements

### Requirement: Variable-Step Stage-Point Interpolation Test

The variable-step (TR-BDF2) engine SHALL accept a step only if, for every unknown (node voltages
and branch currents, including those of voltage sources), the trapezoidal-stage solution at
t + γh lies within `interp_tol` · S of the straight line between the step's start and end
solutions. Here γ = 2 − √2, and S is the largest absolute value seen so far in the run among
the unknowns of the same kind (node voltages, or branch currents). The test SHALL NOT apply to
a restart step that has no trapezoidal stage, to the run's first step, to a step shorter than
1e-7 of the run's span reference, to a deviation within the solve's round-off (linear steps)
or ten times the Newton step tolerance (Newton steps), or within the span of a step whose
deviation does not fall as the step shrinks (a jump). A step that fails SHALL be rejected and
retried smaller, as a step that fails the truncation-error test is; the test SHALL never
enlarge a step, and its ratio SHALL bound the growth of the step after an accepted one.

`interp_tol` SHALL default to 1e-3, and `interp_tol = 0` SHALL switch the test off. The
engine's statistics SHALL report the number of steps the test rejected (`n_interp_rejects`).

The reference circuits are those of
`openspec/changes/update-trbdf2-commutation-resolution/probes/circuits.py`. At the engine's
defaults, `device_loss_summary` SHALL then read the switching energies of a switch whose
commutation node carries no capacitance within these bands of a reference run at a step of at
most a hundredth of the gate ramp:

- 2 % per edge window on the IGBT half-bridge leg and on the 48 V buck;
- 1 % on the stateless gate ramp;
- 0.5 % over the whole run, or the buck's last five periods.

The accepted-step count SHALL stay within 1.3× of the count before this requirement on each
of the nine `trbdf2` golden cases and on `ll08`, `ll12` and `ll14`.

#### Scenario: IGBT leg turn-on at defaults

- **GIVEN** the IGBT half-bridge leg (Level-1 IGBTs, PWL diodes, 5 A into 1 mH, 100 ns gate
  ramps) run for 200 µs on `trbdf2` at its defaults
- **WHEN** `device_loss_summary` reads Q1 over the turn-on window 150.2–151.5 µs
- **THEN** the energy is within 2 % of 14.988 µJ (the `trbdf2` run capped at dt 0.2 ns), where
  it reads 57.13 µJ (+281 %) without the test

#### Scenario: Buck with a capacitance-free switch node

- **GIVEN** the 48 V Level-1 MOSFET buck with a gate RC and a Shockley freewheel diode, and no
  capacitance at the switch node, run for 100 µs on `trbdf2` at its defaults
- **WHEN** `device_loss_summary` reads Q over the turn-off window 93.9–95.0 µs
- **THEN** the energy is within 2 % of 1.1440 µJ (pwl and `trbdf2` at dt 0.1 ns), where it
  reads 0.9836 µJ (−14.0 %) without the test

#### Scenario: Circuits that were already resolved keep their step count

- **GIVEN** any of the nine `trbdf2` golden cases or `ll08`, `ll12`, `ll14`
- **WHEN** it runs at the engine's defaults
- **THEN** its accepted-step count is at most 1.3× the count recorded before the test existed

#### Scenario: The test can be switched off

- **GIVEN** any circuit run on `trbdf2` with `interp_tol = 0`
- **WHEN** the run completes
- **THEN** its results are bit-identical to the engine without this requirement, and
  `n_interp_rejects` is 0

#### Scenario: Restart steps are exempt

- **GIVEN** a step taken as an event's L-stable restart (no trapezoidal stage)
- **WHEN** the step is accepted or rejected
- **THEN** the stage-point interpolation test has not been evaluated on it
