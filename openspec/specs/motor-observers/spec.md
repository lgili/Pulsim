# motor-observers Specification

## Purpose
Sensorless rotor observers for AC machines (`SlidingModeObserver` for the PMSM, `FluxMRASObserver` for the induction machine) as `MixedDomainBlockChain` blocks, with the low-speed limits stated and the closed-loop showcases that check them.
## Requirements
### Requirement: Sliding-Mode Observer (SMO) for PMSM

The library SHALL provide a `SlidingModeObserver` block that estimates rotor electrical position and mechanical speed for a PMSM using only stator-frame voltage commands and current measurements. The observer SHALL plug into `MixedDomainBlockChain` via the standard block interface (`.update(...)` + named input/output channels).

#### Scenario: SMO locks onto rotor angle within startup window

- **GIVEN** an MNA-native PMSM (`add_pmsm_mna`) running at 25 % to 50 % rated speed (the range the showcase holds)
- **WHEN** the `SlidingModeObserver` is tuned per the documented guide (`K_sl` above the peak back-EMF, `compensate_lpf_lag=True`) and has run for at least 10 ms after it took over the angle
- **THEN** the angle error `|theta_hat − theta_true|` is below 5 ° electrical
- **AND** the estimated speed `omega_hat` is within 1 % of the true mechanical speed

#### Scenario: SMO tracks through a speed reversal

- **GIVEN** a closed-loop sensorless PMSM-FOC drive using SMO for the Park transform angle
- **WHEN** the speed reference is reversed from +25 % to −25 % of rated speed
- **THEN** on every sample where the drive uses the SMO angle, its error is below 18.2° (95 % of the torque per amp); below the documented hand-over speed an I-f current vector carries the rotor instead
- **AND** the observer's own angle error exceeds that bound only below the hand-over speed
- **AND** the steady-state speed error after the reversal settles below 1 %

#### Scenario: SMO degrades gracefully at very low speed

- **GIVEN** the same PMSM-FOC sensorless drive
- **WHEN** the rotor speed passes below 3 % of rated speed
- **THEN** the observer surfaces a `low_speed_flag` output (threshold: a set fraction of the rated back-EMF) that downstream code can act on, and clears it above 10 % rated
- **AND** the run produces no non-finite value

### Requirement: Flux-MRAS Observer for Induction Motor

The library SHALL provide a `FluxMRASObserver` block that estimates rotor speed of a squirrel-cage induction motor by comparing voltage-model and current-model rotor-flux estimates and driving the speed-adjustment loop. The observer SHALL conform to the same block-interface used by other `MixedDomainBlockChain` building blocks.

#### Scenario: MRAS tracks rotor speed within tolerance

- **GIVEN** an MNA-native induction machine in a sensorless IFOC drive holding plateaus between 10 % and 100 % rated speed: at 10 % through a 50 % rated load step, and under that load at 25 % to 100 %
- **WHEN** the `FluxMRASObserver` (with `filter_adaptive_model=True`) supplies the rotor speed after the start-up hand-over
- **THEN** the speed error `|omega_hat − omega_true|` stays below 2 % of rated speed across the full operating window

#### Scenario: MRAS startup from standstill

- **GIVEN** an induction machine initially at standstill driven by an open-loop I-f start (current-controlled, field frequency from the reference)
- **WHEN** the closed loop switches over after the speed reference crosses the documented hand-off threshold (5 % ± 1 % rated in the showcase, below the lowest tracked plateau)
- **THEN** the closed-loop transition completes without torque pulsation exceeding 50 % of rated torque
- **AND** the speed is within 1 % rated of the commanded reference within 200 ms of the switchover

### Requirement: Observer Wiring via BlockChain Conventions

Both observers SHALL expose a constructor with motor parameters (Rs, Ls / Lr / Lm, pole_pairs) plus tuning gains, an `update(...)` method matching the existing `BlockChain` block convention, named input channels (`v_alpha`, `v_beta`, `i_alpha`, `i_beta`) and named output channels (the SMO: `theta_hat`, `omega_hat`, the back-EMF estimate and `low_speed_flag`; the MRAS: `omega_hat` and its rotor-flux estimate), and a `reset()` method that returns the internal state to the documented initial condition.

#### Scenario: Observer wired into a closed-loop chain

- **GIVEN** an instance of either `SlidingModeObserver` or `FluxMRASObserver`
- **WHEN** the user adds it to a `MixedDomainBlockChain` via `chain.add("obs", obs, inputs={"v_alpha":..., "v_beta":..., "i_alpha":..., "i_beta":..., "dt": "dt"}, output=(<one name per output>))`
- **THEN** the chain validates successfully (no unresolved-input errors)
- **AND** subsequent blocks can reference the observer outputs via the same `channel:<name>` mechanism used by every other chain block (`channel:theta_hat` for the SMO, `channel:omega_hat` or the name given to it for the MRAS)

