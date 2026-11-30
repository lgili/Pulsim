# benchmark-suite Specification

## Purpose
TBD - created by archiving change remove-cli-benchmark-dependency. Update Purpose after archive.
## Requirements
### Requirement: Python-First Benchmark Execution
The benchmark suite SHALL execute circuit scenarios through Python runtime APIs backed by the v1 kernel and SHALL NOT require an external `pulsim` executable.

#### Scenario: Run benchmark suite without CLI binary
- **WHEN** `benchmark_runner.py` is executed in an environment without a `pulsim` executable
- **THEN** scenarios are executed through Python runtime bindings
- **AND** the run produces standard benchmark artifacts

### Requirement: Backend-Independent Validation Outcomes
The benchmark suite SHALL produce validation outcomes independent of backend type and SHALL NOT mark scenarios as skipped due to missing CLI-only paths.

#### Scenario: Matrix run without CLI binary
- **WHEN** `validation_matrix.py` executes scenarios without an external `pulsim` executable
- **THEN** each scenario returns explicit `passed`, `failed`, or `baseline` status based on validation rules
- **AND** no scenario is skipped solely because execution is via Python runtime

### Requirement: Periodic Scenario Coverage in Matrix
The benchmark suite SHALL execute periodic steady-state scenarios (shooting and harmonic balance) through the Python runtime path.

#### Scenario: Periodic benchmark scenario
- **WHEN** a scenario declares shooting or harmonic balance options
- **THEN** the benchmark runner invokes the corresponding periodic runtime method
- **AND** emits result artifacts and validation status for that scenario

### Requirement: Structured Telemetry Source
Benchmark telemetry SHALL be collected from structured simulation result fields rather than command stdout parsing.

#### Scenario: Collect solver telemetry
- **WHEN** a scenario completes
- **THEN** nonlinear iterations, linear iterations, step counts, rejections, and runtime are read from simulation results
- **AND** telemetry is written to `results.json` in a stable schema

### Requirement: Runtime Parity for ngspice Comparator
The ngspice comparator SHALL use the same Python runtime simulation path as the core benchmark runner.

#### Scenario: Pulsim vs ngspice comparison
- **WHEN** `benchmark_ngspice.py` executes a mapped benchmark pair
- **THEN** Pulsim waveforms are generated through the Python runtime path used by the benchmark suite
- **AND** comparison metrics are computed from those outputs

### Requirement: YAML-first benchmark circuits
The system SHALL define benchmark circuits as YAML netlists compliant with the `netlist-yaml` capability and the `pulsim-v1` schema.

#### Scenario: Load a benchmark circuit
- **WHEN** a benchmark circuit is loaded
- **THEN** the YAML netlist is parsed using the `pulsim-v1` schema
- **AND** the circuit is accepted only if it conforms to `netlist-yaml`

### Requirement: Benchmark metadata
The system SHALL allow benchmark metadata to be provided via a `benchmark` block embedded in the YAML netlist or via a sidecar YAML file.

#### Scenario: Resolve benchmark metadata
- **WHEN** a benchmark circuit is loaded
- **THEN** metadata is resolved from the embedded `benchmark` block
- **OR** a sidecar YAML file if the embedded block is absent

### Requirement: Scenario matrix
The system SHALL allow a benchmark run to define multiple scenarios per circuit, each with solver and integrator settings.

#### Scenario: Run multiple scenarios
- **WHEN** a circuit defines multiple scenarios
- **THEN** the benchmark runner executes each scenario with its specified solver and integrator configuration

### Requirement: Benchmark artifacts
The system SHALL emit standardized benchmark artifacts for each run: `results.csv`, `results.json`, and `summary.json`.

#### Scenario: Produce standardized outputs
- **WHEN** a benchmark run completes
- **THEN** `results.csv` contains per-scenario numeric outputs
- **AND** `results.json` contains structured metadata and telemetry
- **AND** `summary.json` contains pass/fail validation results

### Requirement: Telemetry fields
The system SHALL record solver telemetry including nonlinear iterations, linear iterations, step count, residual norms, and wall-clock runtime.

#### Scenario: Record telemetry
- **WHEN** a benchmark scenario completes
- **THEN** telemetry fields are included in `results.json`

### Requirement: Validation types
The system SHALL support the validation types `analytical`, `reference`, and `ngspice` for benchmark comparisons.

#### Scenario: Validate against a reference
- **WHEN** a benchmark uses validation type `reference`
- **THEN** outputs are compared against the stored baseline data

### Requirement: Validation matrix
The system SHALL provide a validation matrix runner that executes solver and integrator combinations across the benchmark corpus.

#### Scenario: Execute validation matrix
- **WHEN** a validation matrix is invoked
- **THEN** the runner executes each solver/integrator combination for the selected circuits

### Requirement: Frozen Baseline Artifact Governance
The benchmark suite SHALL maintain versioned frozen baselines for KPI comparison, including environment fingerprint metadata.

#### Scenario: Freeze baseline snapshot
- **WHEN** a baseline freeze is created for a benchmark corpus version
- **THEN** artifacts store KPI values and environment fingerprint fields (compiler, flags, machine class)
- **AND** the baseline snapshot is immutable for regression-gate comparisons

#### Scenario: Baseline provenance check
- **WHEN** KPI gate evaluation runs in CI
- **THEN** the evaluator verifies baseline provenance metadata before comparing thresholds
- **AND** fails deterministically if provenance metadata is missing or inconsistent

### Requirement: KPI Non-Regression Gates
Benchmark and validation pipelines SHALL block merge when required KPI thresholds regress beyond configured limits.

#### Scenario: Regression threshold violation
- **WHEN** any required KPI exceeds allowed regression threshold against frozen baseline
- **THEN** CI marks the gate as failed
- **AND** merge is blocked until KPI compliance is restored or thresholds are explicitly revised

#### Scenario: KPI gate pass
- **WHEN** all required KPIs are within approved thresholds for the selected matrix
- **THEN** CI marks the non-regression gate as passed
- **AND** gate status is published in machine-readable artifacts

### Requirement: Canonical KPI Matrix Coverage
The benchmark suite SHALL enforce KPI coverage for converter, linear, stress, and electrothermal scenario classes across canonical runtime modes.

#### Scenario: Matrix execution with class coverage
- **WHEN** the benchmark matrix is executed for release gating
- **THEN** it includes scenario classes `converter`, `linear`, `stress`, and `electrothermal`
- **AND** reports KPI outputs per class and per runtime mode where applicable

### Requirement: Machine-Readable KPI Delta Reports
Each gated run SHALL emit machine-readable KPI delta reports suitable for automated trend and release decisions.

#### Scenario: Publish KPI delta report
- **WHEN** a gated benchmark run completes
- **THEN** artifacts include baseline, current values, absolute/relative deltas, and pass/fail status per KPI
- **AND** report schema remains stable across minor tool updates

### Requirement: Stress Testing Scenarios
The benchmark suite SHALL include complex topologies that stress the non-linear, highly oscillatory, and switching behavior of the runtime solvers.

#### Scenario: LLC Resonant Converter
- **WHEN** simulating `ll11_llc_resonant_converter.yaml`
- **THEN** the solver reliably resolves resonant tank oscillations and soft-switching transitions

#### Scenario: PFC Boost Converter
- **WHEN** simulating `ll12_pfc_boost_continuous.yaml`
- **THEN** the solver efficiently handles continuous conduction mode with active power factor correction switching patterns

#### Scenario: Active Clamp Forward Converter
- **WHEN** simulating `ll13_active_clamp_forward.yaml`
- **THEN** the solver correctly models transformer magnetizing reset and secondary side synchronous rectification

### Requirement: Property-Based Testing Harness
The benchmark/test infrastructure SHALL include a property-based testing harness checking physical invariants across randomly-generated circuits.

#### Scenario: Property suite runs in CI
- **WHEN** the standard CI pipeline runs
- **THEN** the property-based suite executes within a ≤30 s budget
- **AND** failures block the merge

#### Scenario: Failure produces minimal repro
- **GIVEN** a property test that fails on a generated circuit
- **WHEN** Hypothesis shrinks the failure
- **THEN** the minimal repro circuit is emitted as YAML
- **AND** added to the regression corpus

### Requirement: KCL/KVL Per-Step Invariant
Property tests SHALL assert KCL (current balance at every node) and KVL (voltage balance around every loop) at every accepted simulation step within numerical tolerance.

#### Scenario: KCL on accepted step
- **WHEN** any simulation step is accepted
- **THEN** for every non-ground node, the absolute sum of incident currents is below 1e-6 relative to total source magnitude

#### Scenario: KVL on independent loop
- **WHEN** any simulation step is accepted
- **THEN** for every independent loop in the circuit, the sum of branch voltages is below 1e-6 relative tolerance

### Requirement: Tellegen and Energy Invariants
Property tests SHALL assert Tellegen's theorem and lossless energy conservation in compatible test circuits.

#### Scenario: Tellegen invariant
- **WHEN** any simulation step is accepted
- **THEN** `Σ_branches (v_k · i_k)` for compatible v, i is below 1e-6 absolute (with appropriate sign convention)

#### Scenario: Lossless energy conservation
- **GIVEN** a lossless RLC test circuit (R = 0)
- **WHEN** simulation runs across a full transient
- **THEN** `stored_energy(t) - integral(P_src dt)` is below 1e-6 relative tolerance over the transient

### Requirement: Passivity Invariant
Property tests SHALL assert per-element passivity: resistors dissipate (`v·i ≥ 0`), capacitors and inductors balance (cycle-averaged `v·i = 0`).

#### Scenario: Resistor passivity
- **WHEN** a resistor is part of any random circuit
- **THEN** at every step, `v_R · i_R` ≥ 0 within numerical noise

#### Scenario: Capacitor cycle balance
- **GIVEN** a capacitor in a periodic steady-state circuit
- **WHEN** integration over one period completes
- **THEN** `integral(v_C · i_C dt)` over the period is below 1e-6 relative

### Requirement: Periodicity Invariant
Property tests SHALL assert periodicity in periodic-steady-state results: `x(t+T) ≈ x(t)`.

#### Scenario: PWM steady-state periodicity
- **GIVEN** a PWM-driven circuit operating in periodic steady state
- **WHEN** simulation captures two consecutive periods
- **THEN** the state vectors at corresponding phase points match within 1e-4 relative

### Requirement: PWL Mode No-Newton Property
Property tests SHALL assert that in PWL mode within a stable topology window, Newton iteration count is zero.

#### Scenario: PWL stable window
- **GIVEN** a converter operating in PWL mode with no event in the current step
- **WHEN** the step is accepted
- **THEN** `BackendTelemetry.nonlinear_iterations` for that step equals 0

### Requirement: C++ Property Tests
The C++ test suite SHALL include RapidCheck-based property tests for invariants verifiable at MNA stamp level (Tellegen, KCL, KVL).

#### Scenario: C++ property test
- **WHEN** `ctest` runs
- **THEN** the RapidCheck-based property tests execute
- **AND** failures produce shrunken minimal-repro inputs

### Requirement: ZVS / ZCS Detection KPIs
The KPI layer SHALL provide `compute_zvs_fraction`, `compute_zcs_fraction`, and `compute_switching_loss` helpers that operate on captured switch-state and V_DS / I_D waveform data to quantify soft-switching effectiveness.

#### Scenario: LLC tank achieves ZVS
- **WHEN** running `llc_half_bridge_zvs` to steady-state
- **THEN** the KPI `kpi__zvs_fraction` is at least 95 % for both half-bridge switches
- **AND** the KPI `kpi__avg_switching_loss_w` is below 1 % of the rated output power

#### Scenario: Hard-switched buck reference shows no ZVS
- **WHEN** running `buck_hard_switching_loss_reference`
- **THEN** the KPI `kpi__zvs_fraction` is below 5 %
- **AND** the KPI `kpi__avg_switching_loss_w` reports a documented non-zero loss

### Requirement: Soft-Switching Benchmark Coverage
The benchmark suite SHALL include at least two soft-switching benchmarks (LLC and PSFB) that exercise the ZVS detection KPI and validate the ZVS fraction against the topology's design target.

#### Scenario: PSFB lagging-leg ZVS at full load
- **WHEN** running `psfb_full_bridge_zvs` at the documented full-load operating point
- **THEN** both leading-leg switches achieve ≥ 95 % ZVS fraction
- **AND** both lagging-leg switches achieve ≥ 95 % ZVS fraction

### Requirement: Soft-Switching Transitions Against Independent Truths
The test suite SHALL check dead-time commutations with device output capacitances against truths that do not come from a Pulsim run (closed forms in charge and energy, mpmath quadrature or ODE integration, or `benchmarks/tools/exact_truth.py`), on every engine that admits the circuit, each through explicit engine options, and SHALL park a disagreement that is a new defect as a strict xfail named in the change's FINDINGS.md.

#### Scenario: Current-driven transition with a nonlinear C_oss
- **WHEN** a half-bridge leg with C(v) = C0/(1+v/V0)^m across each switch turns its high side off into a constant current I
- **THEN** the time the node reaches each level v equals t_off + ([Q(v_0) − Q(v)] + [Q(V_dc − v) − Q(V_dc − v_0)]) / I within 0.05 ns on the second-order and error-controlled engines

#### Scenario: Partial ZVS from too little inductive energy
- **WHEN** the inductor energy ½·L·i_off² is below ∫₀^{V_dc} C_tot(v)·(V_m − v) dv
- **THEN** the node turns around at the v_min given by the energy balance, within 0.5 V

#### Scenario: LLC half-bridge against the exact truth
- **WHEN** `llc_half_bridge_zvs` runs five switching periods
- **THEN** the tank current at every turn-off and every sample inside each transition agree with `exact_truth.py` within 2.5e-4 A and 0.5 V, and the ZVS fraction is 100 % on both switches

#### Scenario: PSFB against the exact truth
- **WHEN** `psfb_full_bridge_zvs` runs three switching periods
- **THEN** the leakage current at every gate-off agrees with `exact_truth.py` within 5e-3 A, every sample inside each transition within 0.5 V, the output voltage and inductor current averaged over the last period (time weighted) within 1e-3 relative, and the ZVS fraction is 100 % on all four switches

#### Scenario: The truth tool settles a transformer-coupled rectifier
- **WHEN** `exact_truth.py` solves a half-bridge or full bridge feeding an ideal transformer and a diode bridge through a gate edge
- **THEN** it does not fail to find a consistent diode mode, its own diode law holds on every segment, and a dead-time interval agrees with a hand-derived matrix-exponential closed form within 1e-9 relative

### Requirement: Component-Level Electrothermal Validation Matrix
The benchmark and validation suite SHALL assert component-level electrothermal outputs, not only aggregate KPIs.

#### Scenario: Electrothermal reference circuit emits component telemetry
- **WHEN** an electrothermal benchmark circuit completes
- **THEN** reports include per-component losses and temperatures for declared components
- **AND** component metrics are compared against baseline tolerances

#### Scenario: Aggregate-to-component consistency checks
- **WHEN** benchmark post-processing computes aggregate electrothermal KPIs
- **THEN** aggregate totals are consistent with reductions over per-component telemetry
- **AND** inconsistencies fail the gate with deterministic diagnostics

#### Scenario: Thermal-port parser contract regression check
- **WHEN** strict-mode benchmark/parser validation runs include invalid thermal-port configurations
- **THEN** deterministic parser diagnostics are emitted and the run fails as expected

### Requirement: Published-Values Validation Type
The benchmark suite SHALL support a `published` validation type that compares measured KPIs against numerical values quoted from a peer-reviewed textbook or published paper, with one `tolerance_pct` for the case. Each value SHALL name its metric (`mean`, `rms` or `ripple_pkpk`), its observable column and its number, measured over the validation window (`start_time`); the case SHALL carry a `source`. The runner SHALL refuse a case with no `source`, no values, an unknown metric, a missing observable column or a zero value (a zero has no percent error).

#### Scenario: Erickson buck steady-state matches printed values
- **GIVEN** the Erickson CCM buck (24 V, D = 0.5, 50 kHz, 47 uH, 100 uF, 5 ohm; `textbook_erickson_buck_ccm_r5`) declares `validation: { type: published, source: ..., tolerance_pct: 2, start_time: 9.9e-3, values: { v_out: {metric: mean, observable: V(out), value: 12.0}, delta_il: {metric: ripple_pkpk, observable: I(L1), value: 2.5532}, delta_vc: {metric: ripple_pkpk, observable: V(out), value: 0.06383} } }` (peak-to-peak ripples from dI = (Vg - V) D Ts / L and dV = dI Ts / (8 C))
- **WHEN** the runner executes the benchmark and measures each value's metric on its observable over the window
- **THEN** each measured value is within ±2 % of the declared value
- **AND** the measured value and the per-key error are surfaced in results JSON as `published__v_out` and `published__v_out_err_pct`, etc.

#### Scenario: A value without metric and observable is refused
- **GIVEN** a `published` case whose value is a bare number, or that has no `source`
- **WHEN** the runner validates it
- **THEN** `validate_published` raises, and the runner marks the case failed with a `published validation error` message (a missing `source`, no values, an unknown metric, a missing observable column and a zero value are named in it)

### Requirement: Textbook Citation Inline Documentation
Every benchmark using the `published` validation type SHALL include an inline comment block citing the source (authors, title, edition, year and chapter) and writing out every formula with the operating point's numbers substituted, so readers can verify the reference independently. A section, equation or figure number SHALL be quoted only when it has been checked in the book itself; none is invented to fill the block.

#### Scenario: Textbook benchmark includes citation block
- **GIVEN** a benchmark YAML with `validation: type: published`
- **WHEN** a reader opens the YAML
- **THEN** the YAML's header comment names the authors, the textbook, the edition, its year and the chapter, and evaluates each published value's formula at the case's operating point
- **AND** a section, equation or figure number appears only if checked in the book

### Requirement: Textbook Cases Against an Independent Truth
Each textbook reference case SHALL be checked twice: its independent truth (closed form or mpmath orbit, never a simulator number) against the published formula within the published tolerance, and every engine that admits the circuit, run through explicit options, against that truth within a tolerance its method explains.

#### Scenario: DCM point mislabelled as CCM is caught by the truth
- **GIVEN** the Erickson buck at 10 ohm (K = 0.47 < 1 - D)
- **WHEN** its exact periodic orbit is computed
- **THEN** it is in DCM with V_out = 12.25 V, matching the DCM formula within 2 % and the CCM value D * Vg = 12 V not within 2 %

#### Scenario: Every engine meets the truth
- **GIVEN** a textbook case started on its exact orbit
- **WHEN** it runs on pwl (with and without discontinuity_restart), trbdf2, trbdf2 + esdirk43 and dsed
- **THEN** each engine's states and windowed KPIs are within its method's tolerance of the truth, or the case is a strict xfail naming a finding

### Requirement: Long-Duration Numerical Stability
The benchmark suite SHALL include at least one benchmark that runs for ≥ 1 s of simulated time at ≥ 100 kHz switching and validates that the output exhibits no measurable drift (linear regression slope < 1 mV/s) over the second half of the simulation.

#### Scenario: Buck steady-state shows no drift over 1 second
- **WHEN** running `long_run_drift_buck` for 1 s simulated time
- **THEN** the linear regression slope of V(out) over the last 500 ms is below 1 mV/s
- **AND** the energy-conservation KPI `kpi__conservation_residual` is below 1 % over the full run

### Requirement: High-Frequency Switching Coverage
The benchmark suite SHALL include a benchmark running at ≥ 1 MHz switching frequency with appropriately scaled passive components, validating that the timestep machinery handles the cadence.

#### Scenario: 1 MHz GaN buck holds to its analytical steady-state
- **WHEN** running `high_freq_gan_buck` (1 MHz f_sw, L = 1 µH, C = 1 µF, dt = 10 ns)
- **THEN** the steady-state V(out) matches `V_in · duty` to within 1 %

### Requirement: Many-Device Scalability
The benchmark suite SHALL include a case with ≥ 30 simultaneously-active PWL switches and validate that the simulation completes, matches an exact identity and produces a deterministic output. The case is the pytest `test_mmc_8cell_chain_mean_current_and_determinism` (`python/tests/test_long_simulation_stress.py`). Its cost is not asserted (wall-clock assertions are banned in the test suite): the scaling of the per-step cost with the device count is a recorded measurement.

#### Scenario: MMC 8-cell chain runs to completion
- **WHEN** the 8-cell cascaded H-bridge chain (32 switches, RL load) runs 20 ms on each engine of the test
- **THEN** the mean load current matches the exact linear identity N·V·(D_B − D_A) / (R + 2·N·R_on) within the RL settling term (plus the engine's tolerance on the variable-step engines)
- **AND** a second run reproduces the states and the times bit-for-bit

#### Scenario: Per-step cost against device count is measured, not asserted
- **WHEN** `openspec/changes/archive/2026-11-30-add-long-simulation-stress/probes/mmc_scaling.py` runs the chain from 2 to 32 cells (8 to 128 switches)
- **THEN** its table of time per accepted step and log-log slopes is recorded in that change's `FINDINGS.md` ("Task 4.3"), every slope below 2, with no claim past the measured range

