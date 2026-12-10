## ADDED Requirements

### Requirement: Tight-Tolerance trbdf2 Completes A Saturable Cut Set On Every Round-Off Draw
`engine='trbdf2'` at `rtol` from 1e-7 to 1e-10 SHALL complete a run in which a switch forces a
saturable inductor into series with a linear one, on every round-off draw of the circuit, with
the flux-conserving current after the cut.

#### Scenario: Saturable cut set opened by a switch
- **GIVEN** the circuit of `test_release_findings_fs5.py::test_saturable_cut_set_opened_by_a_switch`
  with its parameters moved by 1e-12 relative, 200 draws
- **WHEN** it runs on `trbdf2` at `rtol` 1e-7, 1e-8, 1e-9 and 1e-10
- **THEN** no draw raises `NewtonRoundoffBudgetExceeded`, and the current at 200.1 µs is within
  1e-3 A of 0.908907 A on every draw

### Requirement: Fixed-Engine Hysteretic Full Bridge Is Insensitive To Round-Off Or Documented
The fixed engine SHALL give, with the release defaults, on the hysteretic-primary full bridge of
`test_newton_stall_and_mask_chatter.py`, a last sample whose spread across round-off
draws is below the run's own discretisation error; or, when the owner accepts the measured
spread as a property of that circuit, `docs/known-limitations.md` SHALL state the spread with
its table of draws.

#### Scenario: Spread across draws at 2 ns
- **GIVEN** the hysteretic-primary full bridge at `dt` = 2 ns, 24 draws with `V_BUS`, `A_CORE`
  and `L_GAP` moved by 1e-12 relative
- **WHEN** each draw runs with the release defaults
- **THEN** the peak-to-peak spread of the last sample is smaller than its difference to the same
  circuit at `dt` = 1 ns, or the known-limitations row states the measured spread

### Requirement: Per-Step External Inputs Keep Their Timing Inside Restart Steps
Under the restart rule the engine SHALL apply a `b_extra_fn` that declares itself linear between
the grid instants (`interpolate_between_steps = True`, a value a `step_observer` changes once per
step) inside the three restart steps with the same timing a plain trapezoidal step gives it (the
mean of the two step-end outputs), not as the new output for the whole step. Without the
declaration each read stays a call at its time (a held value that jumps).

#### Scenario: Pinned restart window
- **WHEN** `test_b_extra_and_branch_index_contract.py::test_a_declared_linear_b_extra_keeps_its_timing_inside_a_restart_window` runs with the restart rule on
- **THEN** the outputs seen by the steps ending at 0.79 ... 0.84 ms are 78.47 + k within 0.01,
  k = 0 ... 5

### Requirement: Gate-Ramp Sub-Stepping Takes Only The Steps The Piece Needs
Under the restart rule, a piece inside a level-1 MOSFET or IGBT gate ramp SHALL be sub-stepped by
the number of sub-steps its error needs, not by the `2^max_dt_halvings` cap, while keeping the
value the cap gives.

#### Scenario: The realistic IGBT boost
- **WHEN** `examples/scripts/run_boost_realistic_igbt.py` runs with the 3.0 defaults
- **THEN** V_out is within 0.02 V of 19.751 V and `counters['restart_substeps']` is at most
  504 000 (a tenth of the 5.04 million of 3.0.0)

### Requirement: trbdf2 Without dt Keeps A Coupled-Winding Rectifier Diode In Its Commutation State
`engine='trbdf2'` without `dt` SHALL keep each diode of a forward converter with coupled windings
and an opaque `switch_fn` in the state its commutation rule gives, so that the output agrees with
the same engine run with `dt` = 1e-7 at the same `rtol`.

#### Scenario: Forward converter without dt
- **WHEN** the converter of `projects/converters/forward` runs for 10 ms on `trbdf2` without `dt`
  at `rtol` 1e-3, 1e-5 and 1e-7
- **THEN** no held-diode `RuntimeWarning` is emitted, and V_o (time-weighted mean over the last
  20 %) is within 1e-3 relative of the same engine's run with `dt` = 1e-7 at that `rtol`
  (4.4769 V at `rtol` 1e-3 on 3.0.0)

### Requirement: Floating Subnet Common Mode Stays Bounded After Instantaneous Current Cuts
The stored common-mode voltage of a floating subnet SHALL, after an ideal switch cuts an
inductor current in an instant, stay on every stored row (grid samples and event rows) within a
bound derived for the circuit from its tie and sources and written in the test with its
derivation, and the run SHALL NOT report a voltage beyond it.

#### Scenario: Unclamped flyback of tutorial 03
- **WHEN** the k = 0.95 flyback of `docs/tutorials/03-flyback-isolated.md` runs as printed
  (10 ms, `dt` = 1e-7, restart rule on), and again with a 1 MOhm tie of the user's own and at
  `dt` = 5e-8
- **THEN** no stored row of `sec_gnd` exceeds 1 V and none of `sec_pos` or `vout` exceeds 12 V,
  the differential output stays 10.4116 V within 1e-4 relative, and no voltage-sanity warning
  names `sec_gnd`

### Requirement: Heat Reaches The Thermal Network Under The Restart Rule
The heat a loss port injects into its thermal network SHALL, on the fixed engine under the
restart rule, equal over a run the booked energy (`E_on + E_off + E_cond_table`) minus the heat
still pending at the end of the run, however restart and trapezoidal steps are chained.

#### Scenario: Tutorial 11's closed-loop buck
- **GIVEN** the PLECS-XML buck of `docs/tutorials/11-electrothermal-plecs-buck.md`, restart rule
  on, at `dt` = 1e-6 and 2e-7, with conduction tables only, switching tables only, and both
- **WHEN** the network intake (the thermal capacitors' energy change plus the integral of the
  current into ambient) is compared with the booked energy minus `heat_pending`
- **THEN** they agree within 1e-6 of the booked energy, and the mean junction temperature over
  the last 1 ms at `dt` = 1e-6 is within 0.01 K of 71.1456 C
