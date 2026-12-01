# magnetic-models Specification

## Purpose
TBD - created by archiving change add-magnetic-core-models. Update Purpose after archive.
## Requirements
### Requirement: Saturable Inductor Device
The library SHALL provide a `SaturableInductor` device with flux-linkage state and a configurable B-H curve (table, arctan, or Langevin).

#### Scenario: Linear regime equivalence
- **GIVEN** a `SaturableInductor` with B-H slope = `L_lin / N²` and below-saturation operation
- **WHEN** simulation runs vs equivalent linear `Inductor`
- **THEN** the two simulations differ by ≤0.1% on terminal current waveform

#### Scenario: Saturation transition
- **GIVEN** a `SaturableInductor` with table-defined saturation knee
- **WHEN** the operating flux exceeds the knee
- **THEN** the simulated current accelerates as predicted by the B-H curve within 5%
- **AND** the inverse curve `i(λ)` is monotonic to ensure unique solution

### Requirement: Saturable Transformer Device
The library SHALL provide a `SaturableTransformer` device with per-winding leakage inductance, a saturable magnetizing branch, and optional eddy-current branch per winding.

#### Scenario: Two-winding saturable transformer
- **GIVEN** primary leakage `Lp = 5 µH`, secondary leakage `Ls = 10 µH`, magnetizing `Lm = 2 mH` saturable at λ_sat
- **WHEN** simulation runs with applied primary voltage above saturation knee
- **THEN** the magnetizing current demonstrates saturation behavior matching expected `i_m(λ)`
- **AND** secondary current reflects the saturated magnetizing component

#### Scenario: Cold-start inrush
- **GIVEN** a 1500 VA mains transformer applied at voltage zero crossing
- **WHEN** simulation runs for 5 mains cycles
- **THEN** peak primary current matches analytical Faraday integral within 20%
- **AND** the inrush decays consistent with parasitic resistance

### Requirement: Steinmetz Core Loss
Saturable magnetic devices SHALL accept Steinmetz parameters `(k, α, β)` and report cycle-averaged core loss `P = k · f^α · B^β` in `BackendTelemetry`.

#### Scenario: Sinusoidal flux core loss
- **GIVEN** a saturable inductor with Steinmetz `(k=2.5, α=1.6, β=2.6)` driven by 100 kHz sine flux of B = 0.1 T
- **WHEN** the simulation reaches steady state
- **THEN** the reported `core_loss_avg_W` matches `2.5 · 100000^1.6 · 0.1^2.6` within 10%

#### Scenario: Non-sinusoidal flux uses iGSE
- **GIVEN** a triangular flux waveform from a buck-derived inductor
- **WHEN** core loss is computed
- **THEN** the iGSE (improved Generalized Steinmetz) integral is used over the cycle
- **AND** the result is reported separately from the sinusoidal Steinmetz formula

### Requirement: Jiles-Atherton Hysteresis Model
The library SHALL support an opt-in Jiles-Atherton hysteresis model for saturable devices, parameterized by `(Ms, a, α_jt, k, c)`.

#### Scenario: Hysteresis disabled by default
- **GIVEN** a saturable device with no `jiles_atherton` block
- **WHEN** the simulation runs
- **THEN** only the anhysteretic B-H curve is used
- **AND** no hysteresis loop area appears in the H-B plot

#### Scenario: Hysteresis enabled per device
- **GIVEN** a saturable device with `jiles_atherton: { Ms: ..., a: ..., ... }`
- **WHEN** the simulation runs
- **THEN** the H-B trajectory exhibits a closed hysteresis loop
- **AND** loop area corresponds to per-cycle hysteresis loss

### Requirement: Eddy-Current Lumped Model
Saturable transformer windings SHALL accept an optional `eddy_current: { r_eff, l_eff }` block for skin/proximity loss modeling.

#### Scenario: Litz wire skin effect
- **GIVEN** a winding declared as `litz_strands: 100, strand_diameter: 0.1mm`
- **WHEN** the parser builds the device
- **THEN** the effective `R_eddy(f)` matches analytical litz-wire formula within 10%
- **AND** the eddy-loss contribution is reflected in winding loss telemetry

### Requirement: Magnetic Core Catalog
The repository SHALL host a catalog of magnetic core materials under `python/pulsim/lib/data/cores/<vendor>/<material>.yaml` (package data, behind `pulsim.lib.core`) with at least 4 reference materials, each carrying a `provenance` block.

#### Scenario: Core library lookup
- **GIVEN** YAML netlist with `core_model: ferroxcube/N87`
- **WHEN** the parser loads
- **THEN** the device uses the catalog parameters
- **AND** missing material name produces a deterministic diagnostic with suggestion list

### Requirement: Core Datasheet Importer
The library SHALL provide `pulsim.import_core_datasheet(pdf, manufacturer)` that extracts Steinmetz parameters and B-H curve from typical core datasheets.

#### Scenario: Datasheet import end-to-end
- **GIVEN** a Ferroxcube N87 datasheet PDF
- **WHEN** `import_core_datasheet("n87.pdf", "ferroxcube")` is called
- **THEN** a `CoreParams` dataclass is returned with Steinmetz `(k, α, β)` and B-H curve
- **AND** the dataclass can be serialized to a runnable catalog YAML

### Requirement: Permeance Magnetic Network

The library SHALL provide a magnetic-circuit domain in which a magnetic
node's potential is the magnetomotive force in ampere, the through
variable is the flux rate in volt, a linear permeance `P` [H] obeys
`Φ = P·F`, and a winding of `N` turns couples an electrical port to a
magnetic port by `v = N·dΦ/dt` and `F = N·i`. The elements SHALL be
available through the builder, Python and the YAML types `winding`,
`permeance` and `air_gap` (`P = μ₀·A/l`). A magnetic island without a
reference node SHALL be refused naming one of its nodes. The network
SHALL conserve flux at every node.

#### Scenario: Gapped core inductance
- **GIVEN** a 25-turn winding on a core of 76 mm² and 72 mm with
  `μ_r = 2000` (2.653 µH) in series with a 0.5 mm gap (191.0 nH)
- **WHEN** a voltage step is applied to the winding
- **THEN** the terminal inductance is 111.36 µH within 1e-9 relative

#### Scenario: Three-limb core
- **GIVEN** three limbs of 5 µH, each with a 100-turn winding, joined by
  ideal yokes, and an air return path of 50 nH between the yokes
- **WHEN** the windings are excited in positive sequence and in zero
  sequence
- **THEN** the per-phase inductances are 50 mH and 166.1 µH, each within
  1e-6 relative

#### Scenario: Integrated coupled inductor
- **GIVEN** an EE core with 10-turn windings on outer legs of 2 µH and a
  centre leg of 0.5 µH
- **WHEN** the self and mutual inductances are measured
- **THEN** `L = 111.1 µH` and `k = 0.8` within 1e-6 relative

#### Scenario: Flux is conserved
- **WHEN** any transient with a magnetic network runs
- **THEN** the sum of the fluxes entering each internal magnetic node
  is below 1e-12 of the largest flux, at every step

#### Scenario: Island without a reference
- **WHEN** a magnetic network has no node tied to the reference
- **THEN** building fails with an error naming a node of the island

### Requirement: Equivalence with the T-Model Transformer

A two-winding transformer SHALL give the same terminal behaviour in
permeance form (each winding shunted by its leakage permeance, joined
through the core permeance) as the T-model saturable transformer with
`L_m = N_p²·P_core`, `L_leak,p = N_p²·P_σp`, `L_leak,s = N_s²·P_σs`.

#### Scenario: Below saturation
- **WHEN** both forms run on the same engine and grid with the core
  below its knee
- **THEN** primary and secondary currents agree within 1e-6 relative

#### Scenario: Into saturation
- **GIVEN** the same material law in both forms and a drive reaching
  three times the knee current
- **WHEN** both run
- **THEN** the currents agree within 1e-3 relative
- **AND** the saturated inductance of the 25-turn, 76 mm², 72 mm,
  0.5 mm-gap core is 0.823 µH within 1 %

### Requirement: Nonlinear Permeance

The library SHALL provide a saturable permeance `Φ(F) = A·B(F/l)` built
from the gapped-core material law in closed form or from a `FluxTable`,
and a hysteretic permeance built from the Jiles–Atherton law with its
exact tangent. Both SHALL be stamped in flux form, with `dΦ/dF` the
exact derivative of the evaluated `Φ(F)` and strictly positive. Invalid
geometry or material parameters SHALL be refused naming the element.

#### Scenario: Law is monotone at fine spacing
- **WHEN** `Φ(F)` of a saturable permeance is evaluated at 1 pA-turn
  spacing around zero, the knee and ten times the knee
- **THEN** it is strictly increasing

#### Scenario: Hysteretic permeance equals the hysteretic inductor
- **GIVEN** one core described as a hysteretic permeance with a winding
  and as `add_hysteretic_core_inductor`
- **WHEN** both run with the same excitation
- **THEN** the winding currents agree within 1e-6 relative

### Requirement: In-Loop Core Loss

The library SHALL provide a magnetic resistance `F = R_m·dΦ/dt` for
classical eddy loss and an excess-loss element whose magnetomotive
force follows `c·sign(u)·|u|^0.5` for flux rates `|u| ≫ ε` and is
continuously differentiable at zero. Their dissipation SHALL load the
circuit during the run and SHALL be reported per element.

#### Scenario: Eddy loss under sinusoidal flux
- **GIVEN** a 10-turn winding driven by a 100 V peak sine, with
  `R_m = 0.01 S` in the core branch
- **WHEN** the run reaches steady state
- **THEN** the element dissipates 0.500 W within 1e-4 relative, and the
  source supplies that power

#### Scenario: Excess loss under sinusoidal flux
- **GIVEN** the same drive with an excess-loss element `c = 0.01`,
  `ε = 0.01 V`
- **WHEN** the run reaches steady state
- **THEN** the element dissipates 0.1759 W within 0.5 %

### Requirement: Magnetostatic DC Operating Point

The DC operating point SHALL solve a magnetic network by flux
conservation: at a node whose branches are all permeances, the net flux
equals its initial value.

#### Scenario: Gapped core under DC bias
- **GIVEN** a winding carrying 2 A DC on a core with a gap
- **WHEN** the DC operating point is computed
- **THEN** the magnetomotive force divides between core and gap in
  proportion to their reluctances within 1e-9 relative
- **AND** the transient that follows starts without a flux jump

