# motor-models Specification

## Purpose
TBD - created by archiving change add-motor-models. Update Purpose after archive.
## Requirements
### Requirement: Three-Phase PMSM Device
The library SHALL provide a `PmsmDevice` modeling a three-phase permanent-magnet synchronous motor in the dq reference frame.

#### Scenario: PMSM open-circuit
- **GIVEN** a `PmsmDevice` driven externally at `omega_m`
- **WHEN** the electrical terminals are open-circuit
- **THEN** the back-EMF magnitude equals `psi_pm * omega_e` within 5%
- **AND** the back-EMF frequency equals `omega_m * pole_pairs / (2π)` within numerical tolerance

#### Scenario: PMSM locked rotor
- **GIVEN** a `PmsmDevice` with shaft locked
- **WHEN** AC voltage is applied to dq terminals
- **THEN** the dq currents match `(Vd, Vq) / (Rs + jωL)` impedance within 5%

### Requirement: Induction Motor Device

The library SHALL provide an `InductionMotorDevice` modeling a three-phase squirrel-cage induction motor with a 5th-order dq state-space representation in a configurable reference frame (stationary or synchronous). The device SHALL expose stator currents, rotor flux components, electrical torque, slip, and mechanical speed as observable channels.

#### Scenario: IM no-load operation

- **GIVEN** an `InductionMotorDevice` at synchronous speed with no mechanical load
- **WHEN** the simulation reaches steady state
- **THEN** the slip is approximately zero within `1e-3`
- **AND** the rotor current magnitude is below 5 % of stator nominal

#### Scenario: IM locked-rotor parameter identification

- **GIVEN** an `InductionMotorDevice` with shaft locked
- **WHEN** AC voltage is applied
- **THEN** the input impedance matches the locked-rotor analytical formula within 5 %

#### Scenario: IM slip-torque steady-state curve

- **GIVEN** an `InductionMotorDevice` driven by a fixed three-phase sinusoidal source at rated voltage and frequency
- **WHEN** the mechanical speed is swept across the full slip range from 0 to 1
- **THEN** the simulated electrical-torque vs slip curve matches the analytical Kloss formula within 5 % over the full operating range
- **AND** the peak torque occurs at the analytical slip-at-pullout `s_p = Rr / sqrt(Rs² + (ω·(Ls+Lr))²)` within 5 %

#### Scenario: V/f open-loop ramp from standstill

- **GIVEN** an `InductionMotorDevice` connected to a three-phase voltage source whose magnitude and frequency ramp proportionally from 0 V / 0 Hz to rated voltage / 50 Hz over 0.5 s
- **WHEN** the simulation runs with a constant load torque equal to 50 % of rated
- **THEN** the mechanical speed reaches the steady-state slip operating point within 1 s of the ramp end
- **AND** the stator current envelope stays within 1.5× rated during the ramp

#### Scenario: Indirect FOC torque step response

- **GIVEN** an `InductionMotorDevice` controlled by an indirect-FOC closed-loop chain (slip-frequency computation + decoupled `id`/`iq` PI loops)
- **WHEN** the `iq` reference is stepped from 0 to rated value
- **THEN** the electrical torque reaches 90 % of the analytical steady-state value within one electrical cycle
- **AND** the rotor flux magnitude remains within ±5 % of the commanded value during the transient

### Requirement: BLDC Motor with Trapezoidal Back-EMF
The library SHALL provide a `BldcMotorDevice` with trapezoidal back-EMF and hall-sensor commutation signals.

#### Scenario: BLDC commutation events
- **GIVEN** a `BldcMotorDevice` rotating at constant speed
- **WHEN** hall sensors are read
- **THEN** transitions occur at electrical-position multiples of 60° within tolerance
- **AND** the back-EMF waveform exhibits the expected trapezoidal shape

### Requirement: DC Motor Device
The library SHALL provide a `DcMotorDevice` supporting separately-excited and series-excited configurations.

#### Scenario: DC motor speed step response
- **GIVEN** a `DcMotorDevice` with separately excited field and a step in armature voltage
- **WHEN** the simulation runs to steady state
- **THEN** the speed transient matches the first-order analytical response (`τ_mech`) within 5%

### Requirement: Mechanical Subsystem
The library SHALL provide mechanical components — `Shaft`, `GearBox`, `FlywheelLoad`, `ConstantTorqueLoad`, `FanLoad` — that compose with motor devices via mechanical ports.

#### Scenario: Shaft + flywheel step response
- **GIVEN** a shaft connected to a flywheel load with combined inertia `J`
- **WHEN** a step torque `τ` is applied
- **THEN** the angular acceleration equals `τ/J` within 1%
- **AND** the integrated speed is consistent over time

#### Scenario: Gearbox ratio and efficiency
- **GIVEN** a `GearBox { ratio: 5, efficiency: 0.95 }` between motor and load
- **WHEN** the motor delivers torque `τ_m` at speed `ω_m`
- **THEN** the load sees `τ_l = τ_m * 5 * 0.95` and `ω_l = ω_m / 5`

### Requirement: Frame Transformation Blocks
The library SHALL provide `AbcToDq` and `DqToAbc` Park/Clarke transformation blocks, available as both signal-domain (for control) and electrical-domain (for analytical terminals).

#### Scenario: Park transform round-trip
- **GIVEN** an arbitrary three-phase signal `(va, vb, vc)` and rotor angle `theta`
- **WHEN** `AbcToDq` is followed by `DqToAbc` with the same `theta`
- **THEN** the output equals the input within numerical noise

### Requirement: PMSM-FOC Template

The library SHALL provide a `pmsm_foc_template` instantiating current loops, speed loop, and optional position loop with auto-tuned defaults from motor parameters.

#### Scenario: FOC template current decoupling
- **GIVEN** a `pmsm_foc_template` with id and iq references
- **WHEN** simulation runs with step on iq
- **THEN** id remains within 5% of its reference
- **AND** iq settles to its reference within the designed current-loop time constant

#### Scenario: FOC template speed step
- **GIVEN** a `pmsm_foc_template` with speed reference step
- **WHEN** simulation runs
- **THEN** the speed reaches the reference within 20% of the designed bandwidth time constant
- **AND** id, iq stay within compliance limits

#### Scenario: PMSM-FOC current step

- **GIVEN** a configured PMSM-FOC template at rated speed
- **WHEN** the `iq_ref` is stepped from 0 to rated
- **THEN** the actual `iq` reaches 90 % of `iq_ref` within one electrical period
- **AND** the simulated electromagnetic torque tracks `1.5 * p * psi_pm * iq` within 5 %

### Requirement: Encoder and Hall Sensor Models
The library SHALL provide `EncoderQuadrature`, `HallSensor`, and `Resolver` models suitable for FOC and BLDC commutation.

#### Scenario: Encoder counts shaft revolutions
- **GIVEN** an `EncoderQuadrature { ppr: 1024 }` on a shaft rotating one full revolution
- **WHEN** the encoder counts are read
- **THEN** the count delta equals 4096 (4× quadrature × ppr)

#### Scenario: Hall sensor state at electrical positions
- **GIVEN** a `HallSensor` configured for a 4-pole BLDC
- **WHEN** the rotor passes electrical positions 0°, 60°, 120°, ...
- **THEN** the hall state output transitions at each multiple of 60° electrical

