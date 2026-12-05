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

### Requirement: MNA-Native DC Machine

The library SHALL provide a DC machine that is solved inside the circuit
matrix: armature resistance and inductance, an ideal electromechanical
coupling `v_emf = K·ω` and `T = K·i`, and a speed node whose voltage is
`ω` [rad/s], carrying the inertia `J` as a capacitor, the friction `B`
as a resistor and the load torque as a current source. It SHALL contain
no explicit one-step coupling, SHALL be second-order accurate in the
fixed step, and SHALL run on `pwl`, on `trbdf2` and in the DC operating
point. It SHALL be available through the builder, Python and the YAML
type `dc_machine`. Invalid parameters SHALL be refused naming the
machine.

#### Scenario: Second-order accuracy against the exact solution
- **GIVEN** `R_a = 0.5 Ω`, `L_a = 1 mH`, `K = 0.1 V·s/rad`,
  `J = 1e-5 kg·m²`, a 10 V, 200 Hz sine source, 20 ms
- **WHEN** it runs on `pwl` at dt = 100, 50, 25 and 12.5 µs
- **THEN** the speed error against the exact solution at 12.5 µs is at
  most 1e-4 of the peak speed
- **AND** each halving of the step reduces the error by at least 3.5

#### Scenario: DC operating point
- **GIVEN** 10 V on the armature, `K = 0.1`, `R_a = 0.5 Ω`,
  `T_load = 0.2 N·m`
- **WHEN** the DC operating point is computed
- **THEN** `i = 2 A` and `ω = 90 rad/s` within 1e-9

#### Scenario: Variable-step engine
- **WHEN** the sine-driven case runs on `trbdf2`
- **THEN** the speed error against the exact solution is at most 2e-4

### Requirement: MNA-Native Induction Machine

The library SHALL provide a squirrel-cage induction machine solved as an
implicit device: three stator phase currents and two rotor-flux
components are unknowns of the circuit matrix, the electromagnetic
torque `(3/2)·pp·(L_m/L_r)·(λ_rα·i_sβ − λ_rβ·i_sα)` enters the speed
node, and no quantity is taken from the previous step. Parameters SHALL
be `R_s`, `L_ls`, `R_r`, `L_lr`, `L_m` (referred to the stator),
`pole_pairs`, `J` and `B`. It SHALL run on `pwl` and `trbdf2`, SHALL be
refused by name on an engine that cannot solve it, and SHALL be
available through the builder, Python and the YAML type
`induction_machine`.

#### Scenario: Locked rotor
- **GIVEN** the test machine `R_s = 0.5 Ω`, `L_ls = 2 mH`,
  `R_r = 0.4 Ω`, `L_lr = 2 mH`, `L_m = 60 mH`, 2 pole pairs, fed with
  100 V rms per phase at 60 Hz, speed node held at 0
- **WHEN** the run reaches steady state
- **THEN** the stator current is 57.88 A rms within 0.5 %

#### Scenario: Synchronous speed
- **WHEN** the speed node is held at 188.50 rad/s
- **THEN** the stator current is 4.277 A rms within 0.5 % and the mean
  torque magnitude is below 0.01 N·m

#### Scenario: Torque at slip 0.05
- **WHEN** the speed node is held at 179.07 rad/s
- **THEN** the mean torque is 16.12 N·m and the stator current 12.29 A
  rms, each within 0.5 %

#### Scenario: Engines agree on a start-up
- **WHEN** a free acceleration from standstill runs on `pwl` and on
  `trbdf2`
- **THEN** the speed waveforms differ by less than 1e-3 of the final
  speed

### Requirement: Non-Sinusoidal PM Flux

The MNA-native PMSM SHALL accept the PM flux linkage as a harmonic
series `λ_pm,a(θ_e) = Σ_h ψ_h·cos(h·θ_e + φ_h)`, with phases b and c
displaced by ∓120° electrical, and SHALL compute the back-EMF and the
torque from that series and its exact derivatives. A series with the
fundamental only SHALL be bit-identical to the existing device. A
helper SHALL build the series of a trapezoidal back-EMF from the
back-EMF constant and the flat-top width.

#### Scenario: Trapezoidal back-EMF
- **GIVEN** a BLDC built with a 120° flat top and harmonics up to the
  25th, driven at constant speed with open terminals
- **WHEN** the phase back-EMF is recorded over one electrical period
- **THEN** its RMS deviation from the ideal trapezoid is below 0.5 % of
  the flat-top value

#### Scenario: Fundamental only is unchanged
- **WHEN** a PMSM is built with `ψ_1 = psi_pm` and no other harmonic
- **THEN** its run is bit-identical to the same machine built without
  the harmonic list

### Requirement: Saturation Flux Maps

The MNA-native PMSM SHALL accept flux-linkage maps `λ_d(i_d, i_q)` and
`λ_q(i_d, i_q)`. The maps SHALL be represented as the gradient of one
co-energy function so that `∂λ_d/∂i_q = ∂λ_q/∂i_d`, and the torque SHALL
be `(3/2)·pp·(λ_d·i_q − λ_q·i_d)` from the same function. The fit
residual SHALL be reported. Input tables whose fit residual or
reciprocity defect exceeds the tolerance, or whose incremental inductance matrix is not positive
definite, SHALL be refused naming the map (its source); a map whose
values at zero current disagree with the machine's `L_d`, `L_q`,
`psi_pm` SHALL be refused naming the machine.

#### Scenario: Linear map equals the linear machine
- **GIVEN** maps generated from `L_d = 1 mH`, `L_q = 3 mH`,
  `ψ_pm = 0.05 Wb`
- **WHEN** the machine runs with the maps and with the constants
- **THEN** the two runs agree within 1e-9

#### Scenario: Non-reciprocal tables refused
- **GIVEN** a saturating, cross-coupled map whose `λ_q` table is scaled
  by 1.1 (its cross terms then disagree by 10 %)
- **WHEN** the maps are fitted with the default tolerance
- **THEN** construction fails with an error naming the map's source and
  its reciprocity defect (the tables' cross derivatives against each
  other), and a reciprocal map reports its fit residual

#### Scenario: Saturated locked-rotor step
- **GIVEN** a map sampled from an analytic saturating, cross-coupled
  co-energy and a locked rotor driven by ramped dq voltages
- **WHEN** the machine runs on `pwl` and on `trbdf2`
- **THEN** the dq currents agree with an independent SciPy integration
  of the analytic law within 1e-4 of the steady current

### Requirement: DC Operating Point with Machines

The DC operating point SHALL hold each machine's speed and angle nodes
at their initial conditions, when the circuit contains an induction
machine or a PMSM, and solve the electrical rows with all flux
derivatives zero.

#### Scenario: PMSM at standstill
- **GIVEN** a PMSM with `ω0 = 0`, `θ0 = 0.3 rad`, DC voltages on its
  phases
- **WHEN** the DC operating point is computed
- **THEN** each phase current equals its phase-to-neutral voltage
  divided by `R_s` within 1e-9, where today the solve fails

### Requirement: Observer Machine Deprecation

The observer-based machines SHALL emit a `DeprecationWarning` that
names the MNA-native replacement (`add_dc_motor`, `add_pmsm`,
`add_bldc`, `add_induction_motor` and their `make_*_observer`
functions). They SHALL keep their behaviour until removed.

#### Scenario: Warning names the replacement
- **WHEN** `add_dc_motor(...)` is called
- **THEN** a `DeprecationWarning` is emitted whose message contains
  `add_dc_machine`

