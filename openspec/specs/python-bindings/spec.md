# python-bindings Specification

## Purpose
TBD - created by archiving change remove-cli-benchmark-dependency. Update Purpose after archive.
## Requirements
### Requirement: Runtime-Complete Simulation Objects
Python bindings SHALL expose runtime-complete simulation objects equivalent to v1 kernel execution controls, including `SimulationOptions` and `Simulator`.

#### Scenario: Configure and run simulation through class APIs
- **WHEN** Python code creates `SimulationOptions`, configures solver/integrator fields, and instantiates `Simulator`
- **THEN** the simulation executes with the configured options
- **AND** behavior matches kernel runtime semantics for those options

### Requirement: Periodic Steady-State API Exposure
Python bindings SHALL expose periodic steady-state methods supported by the v1 kernel.

#### Scenario: Run shooting method from Python
- **WHEN** Python code calls `Simulator.run_periodic_shooting(...)`
- **THEN** the method executes and returns structured periodic result fields (status, iterations, residuals)

#### Scenario: Run harmonic balance from Python
- **WHEN** Python code calls `Simulator.run_harmonic_balance(...)`
- **THEN** the method executes and returns structured harmonic-balance result fields

### Requirement: YAML Parser Exposure
Python bindings SHALL expose the v1 YAML parser interfaces needed to load netlists and simulation options with strict diagnostics.

#### Scenario: Parse YAML netlist through bound parser
- **WHEN** Python code loads a YAML netlist via exposed parser bindings
- **THEN** it receives parsed circuit and simulation options objects
- **AND** parser errors/warnings are accessible via Python

### Requirement: Structured Runtime Telemetry Exposure
Python bindings SHALL expose simulation result telemetry fields required by benchmark and validation workflows.

#### Scenario: Access telemetry after transient run
- **WHEN** Python code runs a transient simulation
- **THEN** result telemetry (iterations, rejections, runtime, solver telemetry) is available as structured fields
- **AND** can be consumed without parsing console text

### Requirement: Backward-Compatible Procedural API
Existing procedural entrypoints (`run_transient`, `dc_operating_point`, etc.) SHALL remain available during migration to class-based runtime APIs.

#### Scenario: Existing script uses procedural run API
- **WHEN** an existing Python script calls the procedural API
- **THEN** the script continues to run without mandatory migration in the same release window

### Requirement: Compatibility-Preserving Migration Surface
Python bindings SHALL preserve procedural API compatibility during the migration window while exposing canonical runtime surfaces for new development.

#### Scenario: Existing procedural script
- **WHEN** an existing script calls procedural entrypoints supported in the migration window
- **THEN** execution remains functional without mandatory rewrites
- **AND** deprecation guidance maps the call to canonical runtime APIs

#### Scenario: Canonical runtime usage
- **WHEN** new code uses canonical class-based runtime APIs
- **THEN** behavior matches the same underlying v1 kernel semantics as procedural compatibility paths
- **AND** telemetry parity is preserved

### Requirement: Structured Error and Failure Surface
Python bindings SHALL surface structured kernel diagnostics with stable reason codes and context fields.

#### Scenario: Invalid configuration from Python
- **WHEN** Python provides invalid simulation or solver configuration
- **THEN** bindings raise a structured error with deterministic reason code
- **AND** error context includes relevant field/path metadata

#### Scenario: Runtime failure propagation
- **WHEN** kernel execution terminates with a typed failure reason
- **THEN** Python receives the same reason code and terminal diagnostics
- **AND** no console-text parsing is required

### Requirement: Extension Introspection Surface
Python bindings SHALL expose read-only introspection for registered device, solver, and integrator capabilities.

#### Scenario: Query available runtime capabilities
- **WHEN** Python requests registered extension capabilities
- **THEN** bindings return structured metadata for available devices/solvers/integrators
- **AND** reported capabilities match active kernel registry state

### Requirement: KPI Telemetry Contract for Tooling
Python simulation results SHALL expose KPI-critical telemetry fields required by benchmark and regression tooling.

#### Scenario: Collect KPI telemetry from Python run
- **WHEN** benchmark tooling runs scenarios through Python bindings
- **THEN** result objects include fields needed for convergence, accuracy, runtime, event, and fallback KPIs
- **AND** the field schema is stable for automated consumers

### Requirement: AC and FRA Methods on Simulator
Python bindings SHALL expose `Simulator.run_ac_sweep(options)` and `Simulator.run_fra(options)` returning structured results.

#### Scenario: Run AC sweep from Python
- **WHEN** Python code instantiates `AcSweepOptions(f_start=1, f_stop=1e6, points_per_decade=20, ...)` and calls `sim.run_ac_sweep(options)`
- **THEN** the call returns an `AcSweepResult` with frequencies, magnitudes, phases, real/imag arrays
- **AND** the arrays are contiguous numpy arrays interoperable with matplotlib

#### Scenario: Run FRA from Python
- **WHEN** Python code calls `sim.run_fra(FraOptions(...))`
- **THEN** the returned `FraResult` exposes the same shape as `AcSweepResult` plus `thd_at_frequency`
- **AND** convergence diagnostics are accessible

### Requirement: Linearization Method on Simulator
Python bindings SHALL expose `Simulator.linearize_around(x_op, t_op=0.0)` returning sparse `(E, A, B, C, D)` matrices.

#### Scenario: Linearize from Python
- **WHEN** Python calls `sim.linearize_around(dc_result.solution)`
- **THEN** the returned object exposes `E`, `A`, `B`, `C`, `D` as scipy sparse matrices
- **AND** the matrices can be passed to scipy `signal.dlti` or `control.ss` for downstream analysis

### Requirement: Bode/Nyquist Plotting Helpers
Python bindings SHALL provide `pulsim.bode_plot(result, ax=None, ...)` and `pulsim.nyquist_plot(result, ...)` for fast visualization.

#### Scenario: Bode plot end-to-end
- **WHEN** Python code runs `pulsim.bode_plot(ac_result)` with default arguments
- **THEN** matplotlib axes are returned showing magnitude (dB) and phase (deg) vs frequency (log-x)
- **AND** the plot is publication-quality without further user formatting

#### Scenario: Overlay AC and FRA
- **WHEN** Python code runs `pulsim.fra_overlay(ac_result, fra_result)`
- **THEN** both curves are plotted with distinct labels
- **AND** delta annotations highlight any region exceeding 1 dB / 5° divergence

### Requirement: Export Helpers
Python bindings SHALL provide CSV and JSON export for AC and FRA results.

#### Scenario: CSV export
- **WHEN** Python calls `pulsim.export_ac_csv(ac_result, "out.csv", format="magphase")`
- **THEN** a CSV with columns `f, mag_db, phase_deg` is written
- **AND** an alternative `format="complex"` writes `f, re, im`

#### Scenario: JSON round-trip
- **WHEN** Python calls `pulsim.export_ac_json(ac_result, "out.json")` and later `pulsim.load_ac_result("out.json")`
- **THEN** the loaded result is bit-identical to the original

### Requirement: Python Template Builder API
Python bindings SHALL expose `pulsim.templates.<name>(...)` builder functions that return ready-to-simulate `Circuit` objects.

#### Scenario: Buck builder from Python
- **WHEN** Python code calls `pulsim.templates.buck(vin=48, vout=12, pout=240, fsw=100e3)`
- **THEN** a `Circuit` is returned with all template wiring expanded
- **AND** the circuit can be used with `Simulator(circuit, options)` directly

#### Scenario: Builder reports parameters used
- **GIVEN** a builder call with partial parameters relying on auto-design
- **WHEN** `circuit.template_metadata()` is called
- **THEN** the returned dict includes the resolved parameter set including auto-designed values

### Requirement: Template Listing and Introspection
Python bindings SHALL expose `pulsim.list_templates()` and `pulsim.describe_template(name)` for runtime discovery.

#### Scenario: List templates
- **WHEN** Python calls `pulsim.list_templates()`
- **THEN** a list of `(name, version, description)` tuples is returned
- **AND** the list is stable across runs

#### Scenario: Describe template
- **WHEN** Python calls `pulsim.describe_template("buck_template")`
- **THEN** a structured object is returned with parameter schema, defaults, and links to docs

### Requirement: Template Use with Parameter Sweep
Templates SHALL be composable with the parameter-sweep API (post-`add-monte-carlo-parameter-sweep` landing).

#### Scenario: Buck parameter sweep
- **GIVEN** Python code that creates a template via builder and varies `Lout`
- **WHEN** the parameter sweep runs
- **THEN** each instance is a fresh template expansion
- **AND** results aggregate per parameter setting

### Requirement: Python Codegen API
Python bindings SHALL expose `pulsim.codegen.generate(circuit, target, step, out_dir, **opts)` and `pulsim.codegen.run_pil_bench(out_dir)`.

#### Scenario: Programmatic codegen
- **GIVEN** a `Circuit` object built via templates or YAML
- **WHEN** Python calls `pulsim.codegen.generate(circuit, "c99", 1e-6, "gen/")`
- **THEN** the output directory contains `pulsim_model.{c,h}`, `pulsim_topologies.c`, `Makefile`
- **AND** the function returns a `CodegenSummary` with budgets and warnings

#### Scenario: PIL bench programmatic
- **WHEN** Python calls `pulsim.codegen.run_pil_bench("gen/")`
- **THEN** the bench compiles the generated C, runs against native Pulsim, and returns `PilBenchResult` with parity verdict
- **AND** divergence above tolerance raises `PilParityError`

### Requirement: Sweep API in Python
Python bindings SHALL expose `pulsim.sweep(circuit_factory, parameters, metrics, executor, n_workers, seed)` returning a `SweepResult` object.

#### Scenario: Sweep call
- **WHEN** Python code calls `pulsim.sweep(circuit_factory, params_dict, metrics_list, executor="joblib", n_workers=8, seed=42)`
- **THEN** the sweep executes per spec
- **AND** returns a `SweepResult` with `to_pandas()`, `percentile()`, `failed` accessors

### Requirement: Distribution Helper Classes
Python bindings SHALL expose `pulsim.Distribution.{normal, uniform, loguniform, triangular, beta, custom}` for parameter declaration.

#### Scenario: Custom distribution
- **GIVEN** a Python callable `f(rng) -> sample`
- **WHEN** `Distribution.custom(f, n=500)` is supplied as a parameter spec
- **THEN** the sweep draws 500 samples via `f` with the seeded RNG

### Requirement: Sensitivity and Optimization Wrappers
Python bindings SHALL expose `pulsim.sensitivity(sweep_result, target_metric)` and (stretch) `pulsim.optimize(circuit_factory, objective, bounds, ...)`.

#### Scenario: Sensitivity from sweep
- **GIVEN** a Sobol sweep on 5 parameters and a target metric
- **WHEN** `pulsim.sensitivity(result, "efficiency")` is called
- **THEN** first-order and total-order Sobol indices per parameter are returned
- **AND** the values are deterministic given the seed

### Requirement: Python FMU Export and Import API
Python bindings SHALL expose `pulsim.fmu.export(circuit_or_path, fmu_path, **opts)` and `pulsim.fmu.load(fmu_path)`.

#### Scenario: Programmatic FMU export
- **GIVEN** a `Circuit` and an export configuration dict
- **WHEN** Python calls `pulsim.fmu.export(circuit, "buck.fmu", version="2.0", type="cs", inputs=[...], outputs=[...])`
- **THEN** the file `buck.fmu` is created
- **AND** the function returns an `FmuExportSummary` with the model description and validation result

#### Scenario: Programmatic FMU import as block
- **WHEN** Python calls `pulsim.fmu.load("foreign.fmu")` and uses the returned object as a `Circuit` block
- **THEN** the FMU is instantiated and its inputs/outputs are accessible by name
- **AND** the block participates in the simulation as a signal-domain component

### Requirement: Robustness Tier Surface in Python
Python bindings SHALL expose `pulsim.RobustnessTier` enum and `SimulationOptions.robustness` field.

#### Scenario: Set tier from Python
- **WHEN** Python code does `options.robustness = pulsim.RobustnessTier.Aggressive`
- **THEN** the simulation resolves the same profile as YAML-driven `simulation.robustness: aggressive`
- **AND** both invocations produce identical `BackendTelemetry.robustness_profile`

### Requirement: Deprecation of Python Wrapper Retry Layer
The Python wrapper retry layer in `pulsim/__init__.py:run_transient` (auto-bleeders, dt-halving retries) SHALL log a deprecation warning when triggered, with guidance pointing to the kernel-level robustness profile.

#### Scenario: Retry deprecation warning
- **GIVEN** legacy retry path is reached (e.g., behind `PULSIM_LEGACY_RETRY_FALLBACK=1`)
- **WHEN** the retry executes
- **THEN** a one-time deprecation warning is emitted
- **AND** the warning message names the replacement mechanism (`SimulationOptions.robustness`)

#### Scenario: Default path bypasses wrapper retry
- **GIVEN** PWL engine is resolved as the default for the circuit (post `refactor-pwl-switching-engine`)
- **WHEN** `run_transient` is called
- **THEN** the wrapper does not invoke retry/auto-bleeder logic
- **AND** the kernel handles recovery via the resolved robustness profile

### Requirement: Profile Inspection from Python
Python bindings SHALL expose `Simulator.options.robustness_profile` as a read-only structured object for debugging.

#### Scenario: Inspect resolved profile
- **WHEN** Python reads `sim.options.robustness_profile.newton_max_iter`
- **THEN** the value reflects the kernel-resolved profile
- **AND** Python users can compare profiles between runs deterministically

### Requirement: Modular pybind11 Binding Layout
The Python bindings SHALL be split across multiple translation units under `python/bindings/`, each ≤500 lines, with a single `main.cpp` orchestrator file containing the `PYBIND11_MODULE` entry.

#### Scenario: Modular layout
- **WHEN** the project is built
- **THEN** `python/bindings/` contains per-domain files (`devices.cpp`, `control.cpp`, `simulation.cpp`, `parser.cpp`, `solver.cpp`, `thermal.cpp`, `loss.cpp`, `analysis.cpp`, `main.cpp`)
- **AND** each non-main file ≤500 lines
- **AND** `main.cpp` calls `register_<domain>(m)` from each module

#### Scenario: Editing one domain
- **GIVEN** a one-line edit in `bindings/devices.cpp`
- **WHEN** an incremental build runs
- **THEN** only `bindings/devices.cpp` recompiles
- **AND** the link step pulls cached objects for unchanged domains

### Requirement: Build-Time Performance Targets
The build SHALL meet target metrics for clean and incremental builds:

#### Scenario: Clean build target
- **WHEN** a clean build runs on a CI baseline machine
- **THEN** total wallclock is at most 75% of the pre-refactor baseline
- **AND** the metric is recorded in CI artifacts

#### Scenario: Incremental build target
- **GIVEN** a one-line edit in any single source file
- **WHEN** an incremental build runs
- **THEN** wallclock is ≤10% of clean-build wallclock
- **AND** only the touched object plus the link step are recompiled

### Requirement: Public API Stability During Refactor
The bindings refactor SHALL preserve the existing Python public API and ABI bit-for-bit.

#### Scenario: Existing user notebooks
- **GIVEN** any existing example notebook in `examples/notebooks/`
- **WHEN** executed against the refactored bindings
- **THEN** results are bit-identical to pre-refactor
- **AND** no user-facing import or call requires modification

### Requirement: Component Introspection Binding
Python bindings SHALL expose `components()` on `CircuitBuilder` and on `Circuit`, matching the kernel contract, with each descriptor returned as a plain dict, and `CircuitBuilder.node_position_hint(node_id)` for the node role hints (a frozen `Circuit` has no hint accessor).

#### Scenario: components() from Python
- **WHEN** Python code calls `circuit.components()` on a `CircuitBuilder` or on the `Circuit` that `b.build()` returns
- **THEN** the call returns a list of dicts
- **AND** each dict has the keys `name` (str), `kind` (str), `nodes` (tuple of int node ids, ground `-1`), `params` (dict[str, float]) and `branch_id` (int)

#### Scenario: node_position_hint() from Python
- **WHEN** Python code calls `b.node_position_hint(node_id)` on a `CircuitBuilder`
- **THEN** the call returns a string in `{"ground", "source_pos", "source_neg", "load", "internal"}`

### Requirement: Schematic Rendering Surface
Python bindings SHALL provide a `pulsim.schematic` module that renders a Circuit to an image file and produces a JSON-serializable layout for GUI consumers.

#### Scenario: One-shot render to PNG
- **WHEN** Python code calls `pulsim.schematic.render(circuit, "out.png")` on a circuit built via the public Circuit API
- **THEN** the call writes a non-empty PNG file
- **AND** the call raises no exception when the `[schematic]` extra is installed

#### Scenario: One-shot render to SVG
- **WHEN** the destination path ends in `.svg`
- **THEN** the call writes a well-formed SVG file parseable by standard XML libraries

#### Scenario: Layout for GUI auto-place
- **WHEN** Python code calls `pulsim.schematic.compute_layout(circuit).to_json()`
- **THEN** the call returns a dict with keys `components`, `wires`, `junctions`, `canvas`, and `schema_version`
- **AND** every numeric coordinate is a finite float
- **AND** `schema_version` equals the string `"schematic-v1"`

#### Scenario: Missing optional dependency at import time
- **WHEN** Python imports `pulsim.schematic` without `schemdraw` or `networkx` installed
- **THEN** the import succeeds without raising

#### Scenario: Missing optional dependency at render time
- **WHEN** `pulsim.schematic.render(...)` is called and `schemdraw` is not installed
- **THEN** the call raises `ImportError` with a message containing the install instruction `pip install pulsim[schematic]`

### Requirement: Switching-Device Analog Symbols in Schematic Render
`pulsim.schematic.render` SHALL produce SVG output where MOSFET, IGBT, and voltage-controlled switch components are drawn with dedicated analog schematic symbols instead of falling back to a labeled generic rectangle.

#### Scenario: Render a MOSFET in a boost converter
- **WHEN** a circuit containing a MOSFET (e.g. the `Q1` in `boost_pfc`) is rendered via the default netlistsvg backend
- **THEN** the SVG contains an element with the canonical N-channel MOSFET symbol (gate stub, channel rectangle, drain/source terminals)
- **AND** does NOT contain a `s:type="generic"` element for that component

#### Scenario: Render an IGBT
- **WHEN** a circuit containing an IGBT is rendered
- **THEN** the SVG contains an element with the IGBT symbol (MOSFET body + collector triangle)

#### Scenario: Render a voltage-controlled switch
- **WHEN** a circuit containing a vcswitch (e.g. the `S1` in `buck_converter`) is rendered
- **THEN** the SVG contains an element with the vcswitch symbol (pivoting bar with explicit control terminal)

### Requirement: Python Preset Enum and Factory

The Python module SHALL expose `pulsim.Preset` (mirror of
`pulsim::v1::Preset`) with the four values `Auto`, `Fast`,
`Robust`, `HighFidelity`, and SHALL expose
`pulsim.SimulationOptions.from_preset(preset, dt, tstop)` as a
classmethod factory.

`pulsim.Preset` SHALL appear in `pulsim.__all__` and be re-exported
from the top-level package.

#### Scenario: Python user constructs options from a preset

- **GIVEN** a Python user writes
  `opts = pulsim.SimulationOptions.from_preset(
      pulsim.Preset.Robust, 1e-6, 1e-3)`
- **WHEN** they pass `opts` to `pulsim.Simulator(circuit, opts)` and
  call `run_transient()`
- **THEN** the simulation runs with the Robust preset's tuning
- **AND** no other field on `opts` needs to be set

#### Scenario: Preset is iterable from Python

- **GIVEN** a Python user writes `list(pulsim.Preset)`
- **WHEN** they print the result
- **THEN** the list contains exactly four entries:
  `[Preset.Auto, Preset.Fast, Preset.Robust, Preset.HighFidelity]`

### Requirement: AdvancedOptions Python Namespace

The Python module SHALL expose `opts.advanced` as a nested namespace
on `SimulationOptions`, with sub-objects `newton`, `timestep`, `lte`,
`bdf_order`, `dc`, `stiffness`, `fallback`, `formulation`, and
`linear_solver`.

Existing top-level field accessors (e.g. `opts.newton_options`,
`opts.timestep_config`) SHALL continue to work for one release as
`@property` shims that forward to `opts.advanced.*` and emit a
`DeprecationWarning` on first access per process.

#### Scenario: Advanced namespace is the canonical path

- **GIVEN** a Python user writes
  `opts.advanced.newton.max_iterations = 100`
- **WHEN** the simulator runs
- **THEN** the underlying `NewtonOptions::max_iterations` is set to
  100

#### Scenario: Legacy alias still works

- **GIVEN** legacy code that writes `opts.newton_options.max_iterations
  = 100`
- **WHEN** the field is set
- **THEN** the value is forwarded to `opts.advanced.newton.max_iterations`
- **AND** a `DeprecationWarning` is raised on first access per process

### Requirement: SimulationOptions Python Surface

The Python `SimulationOptions` class SHALL expose the following
top-level fields and no others:

- `tstart`, `tstop`, `dt`, `dt_min`, `dt_max` (essential timing)
- `step_mode` (`StepMode.Fixed | StepMode.Variable`)
- `switching_mode` (`SwitchingMode.Auto | Ideal | Behavioral`)
- `integrator` (`Integrator` enum, narrowed to the curated 5-value set)
- `linear_solver_kind` (`LinearSolverKind.Auto | Direct | Iterative`)
- `enable_losses`, `enable_events`, `enable_bdf_order_control`
  (existing feature toggles)
- `advanced` (the `AdvancedOptions` namespace defined in the ADDED
  requirement above)

Deprecated top-level fields (`newton_options`, `timestep_config`,
`lte_config`, `bdf_config`, `dc_config`, `stiffness_config`,
`fallback_policy`, `formulation_mode`, `linear_solver`,
`adaptive_timestep`, `direct_formulation_fallback`) SHALL remain
accessible via `@property` shims for one release with
`DeprecationWarning` emitted on first access.

#### Scenario: Top-level dir() shows the slim surface

- **GIVEN** a Python user calls `dir(opts)` on a fresh
  `SimulationOptions`
- **WHEN** they grep for fields starting with letters (not
  underscores)
- **THEN** they see at most 15 top-level fields
- **AND** `advanced` appears as a sub-namespace handle

#### Scenario: Removed integrator values raise from Python

- **GIVEN** a Python user writes
  `opts.integrator = pulsim.Integrator.BDF3` in v0.11
- **WHEN** the assignment runs
- **THEN** a `DeprecationWarning` is raised

#### Scenario: Removed integrator values fail hard in v0.12

- **GIVEN** a Python user writes
  `pulsim.Integrator.BDF3` in v0.12 after the removal cycle
- **WHEN** the attribute is accessed
- **THEN** an `AttributeError` is raised because the enum value no
  longer exists

### Requirement: YAML / Python Surface Parity

The Python `SimulationOptions` API SHALL stay in surface parity with
the YAML `simulation:` block: every field the YAML parser recognises
SHALL have a Python equivalent on either `SimulationOptions` or
`SimulationOptions.advanced.*`, and every Python field SHALL be
expressible in YAML.

#### Scenario: YAML preset round-trips through Python

- **GIVEN** a YAML file with `simulation.preset: robust`
- **WHEN** the YAML parser loads it and exposes the result to Python
- **THEN** the resulting `SimulationOptions` is equivalent to
  `SimulationOptions.from_preset(pulsim.Preset.Robust, dt, tstop)`

#### Scenario: Python advanced field round-trips through YAML

- **GIVEN** Python code that sets
  `opts.advanced.newton.max_iterations = 100`
- **WHEN** the options are serialized to YAML via the parser's
  reverse path
- **THEN** the YAML contains
  `simulation.advanced.newton.max_iterations: 100`

### Requirement: Fixed-Step Resolution Diagnostics in Python

`pulsim.simulate` SHALL accept `resolution_diagnostics` (default
`True`), and a fixed-step result SHALL expose `res.resolution` with the
per-sample truncation trace aligned with `res.times`, the worst value
with the name of its branch and its time, the number of branches the
estimate covered, and the ringing records with node or branch names.
`res.resolution` SHALL be `None` for the variable-step and exact
engines and when the option is off. `simulate` SHALL emit exactly one
`pulsim.ResolutionWarning` (a `UserWarning` subclass) per call when
the worst relative truncation exceeds 1e-2 or a ringing record exists;
the message SHALL name the variable and the time and SHALL offer a
smaller `dt` or omitting `dt`.

#### Scenario: Under-resolved run warns once
- **GIVEN** a 10 V step into 1 kΩ and 1 nF (τ = 1 µs) with the
  capacitor on node `a`
- **WHEN** `simulate(b, t_end=100e-6, dt=1e-5)` is called
- **THEN** exactly one `ResolutionWarning` is emitted and it names
  node `a`
- **AND** `res.resolution.lte_max > 0.1` and
  `len(res.resolution.ringing) >= 1`

#### Scenario: Resolved run is silent
- **GIVEN** the same RC
- **WHEN** `simulate(b, t_end=100e-6, dt=1e-8)` is called
- **THEN** no `ResolutionWarning` is emitted and
  `res.resolution.lte_max < 1e-5`

#### Scenario: Trace is aligned with the samples
- **GIVEN** a fixed-step run with `store_every=10`
- **WHEN** the result is read
- **THEN** `len(res.resolution.lte) == len(res.times)` and each entry
  is the largest estimate of the ten steps before its sample

#### Scenario: Option off and other engines
- **GIVEN** `resolution_diagnostics=False`, or a run without `dt`
- **WHEN** the result is read
- **THEN** `res.resolution` is `None` and no `ResolutionWarning` is
  emitted

### Requirement: Initial Conditions via Builder

The `CircuitBuilder` SHALL accept optional initial-condition kwargs on its passive helpers — `c0=None` on `add_capacitor(name, from, to, C, c0=…)` (capacitor voltage in volts) and `i0=None` on `add_inductor(name, from, to, L, i0=…)` (inductor current in amps). When set to a non-`None` value, the builder SHALL store the IC against the device's branch metadata.

Additionally, `CircuitBuilder.set_initial(device_name, value)`
SHALL be supported to attach or override an IC after the device
has been added. The method SHALL raise `KeyError` if
`device_name` doesn't match a registered capacitor or inductor.

When `pulsim.simulate(builder, ..., initial_state=None)` is
invoked with `initial_state=None` AND the builder has recorded
one or more ICs, the simulator SHALL auto-synthesise the
`initial_state` ndarray by populating each IC's slot from the
builder record and zero elsewhere. When the caller passes an
explicit `initial_state=array`, that array SHALL take precedence
and the recorded ICs SHALL be ignored (no merging, no warning).

#### Scenario: Capacitor IC via kwarg
- **GIVEN** a builder with
  `add_capacitor("C1", "v", "gnd", 1e-6, c0=5.0)`
- **WHEN** Python calls
  `pulsim.simulate(builder, t_end=1e-3, dt=1e-6)` (no
  `initial_state`)
- **THEN** the first sample voltage at node `"v"` equals `5.0` V
  within `1e-9` floating-point tolerance.

#### Scenario: Inductor IC via kwarg
- **GIVEN** a builder with
  `add_inductor("L1", "a", "b", 1e-3, i0=0.5)`
- **WHEN** Python calls
  `pulsim.simulate(builder, t_end=1e-3, dt=1e-6)`
- **THEN** the first sample current through `"L1"` equals
  `0.5` A within `1e-9` tolerance and the sign convention
  matches `add_inductor(name, from, to, …)` (current positive
  from `"a"` to `"b"`).

#### Scenario: Override IC post-hoc
- **GIVEN** a builder with `add_inductor("L1", "a", "b", 1e-3)`
  (no IC) followed by `builder.set_initial("L1", 0.5)`
- **WHEN** Python calls `pulsim.simulate(builder, t_end=1e-3,
  dt=1e-6)`
- **THEN** the first sample current through `"L1"` equals
  `0.5` A within `1e-9` tolerance.

#### Scenario: set_initial on unknown device
- **GIVEN** a builder with no device named `"X1"`
- **WHEN** Python calls `builder.set_initial("X1", 0.0)`
- **THEN** the call raises `KeyError` with a message that
  contains `"X1"`.

#### Scenario: Explicit initial_state wins over builder ICs
- **GIVEN** a builder with `c0=5.0` on `"C1"`
- **WHEN** Python calls
  `pulsim.simulate(builder, ..., initial_state=np.zeros(builder.state_size))`
- **THEN** the first sample at node `"v"` equals `0.0` V, NOT
  `5.0`.

### Requirement: Builder Aliases for GUI Round-Tripping

The `CircuitBuilder` SHALL expose `set_alias(human_name, *, node=None, branch=None)` to register a secondary name that resolves to the same canonical electrical entity as the underlying node or branch. Exactly one of `node=` or `branch=` SHALL be non-`None`; passing both, neither, or an empty string SHALL raise `ValueError`.

The `human_name` SHALL NOT collide with an existing canonical
node, branch, or device name; collision SHALL raise `ValueError`.

`CircuitBuilder.aliases()` SHALL return a `dict[str, AliasTarget]`
mapping each registered human name to its canonical target.
`AliasTarget` is a named tuple
`(kind: Literal["node", "branch"], name: str)`.

`node_id_of` / `branch_index_of` / `switch_index_of` (when the
named-lookup proposal lands) SHALL consult `aliases_` before
raising `KeyError`. Alias lookups never override canonical
lookups; canonical wins on collision (but the collision is
rejected at `set_alias` time so this is dead code in practice).

#### Scenario: Alias resolves through node_id_of
- **GIVEN** a builder with
  `add_voltage_source("V1", "node_42", "gnd", 12.0)` and a
  subsequent `builder.set_alias("vin", node="node_42")`
- **WHEN** Python calls `builder.node_id_of("vin")`
- **THEN** the returned value equals
  `builder.node_id_of("node_42")`.

#### Scenario: Alias collision with canonical name is rejected
- **GIVEN** a builder with a node named `"vout"`
- **WHEN** Python calls `builder.set_alias("vout",
  node="node_42")`
- **THEN** `set_alias` raises `ValueError` because `"vout"` is
  already a canonical name.

#### Scenario: Setting both `node=` and `branch=` is rejected
- **WHEN** Python calls `builder.set_alias("x", node="a",
  branch="L1")`
- **THEN** `set_alias` raises `ValueError`.

#### Scenario: Setting neither `node=` nor `branch=` is rejected
- **WHEN** Python calls `builder.set_alias("x")` (no kwargs)
- **THEN** `set_alias` raises `ValueError`.

#### Scenario: aliases() round-trips through GUI metadata
- **GIVEN** a builder with
  ```
  builder.set_alias("vin",  node="node_42")
  builder.set_alias("vout", node="node_43")
  ```
- **WHEN** Python calls `builder.aliases()`
- **THEN** the returned dict equals
  ```
  {"vin":  AliasTarget(kind="node", name="node_42"),
   "vout": AliasTarget(kind="node", name="node_43")}
  ```.

### Requirement: Cancellation on All Top-Level Analyses

Every long-running top-level analysis SHALL accept a `should_continue: Callable[[], bool] | None = None` kwarg — concretely `pulsim.simulate`, `pulsim.compute_dc_op`, `pulsim.run_ac_sweep`, `pulsim.run_mna_sweep`, and `pulsim.compute_temperature`. When the callback is non-`None`, each function SHALL invoke it at well-defined checkpoints:

- `simulate`: between accepted steps (existing behavior;
  unchanged for backward compatibility).
- `compute_dc_op`: between Newton iterations of the main solve.
- `run_ac_sweep` / `run_mna_sweep`: after each frequency point /
  sweep parameter completes.
- `compute_temperature`: between Foster convolution chunks,
  every 1000 samples or every 1 % of the trace (whichever is
  more frequent).

When the callback returns `False`, the function SHALL terminate
promptly (within one checkpoint interval) with a
`pulsim.Cancelled` exception (subclass of `RuntimeError`). The
exception SHALL carry context attributes identifying where the
cancellation occurred:
- `iteration: int` for `compute_dc_op`
- `point_index: int` for `run_ac_sweep` / `run_mna_sweep`
- `chunk_index: int` for `compute_temperature`
- `t: float` for `simulate`

When the callback is `None` (default), behavior SHALL be
bit-identical to the pre-change implementation (no perf
overhead from the cancellation infrastructure).

#### Scenario: Cancel DC OP mid-Newton
- **GIVEN** a builder for which `compute_dc_op` takes 6 Newton
  iterations to converge under default settings
- **WHEN** Python passes a `should_continue` that returns
  `True` for the first 3 calls and `False` thereafter
- **THEN** the call raises `pulsim.Cancelled`
- **AND** the exception's `iteration` attribute equals `3`.

#### Scenario: Cancel AC sweep between points
- **GIVEN** an `run_ac_sweep` configured for 50 frequency points
- **WHEN** Python passes a `should_continue` that returns
  `False` after the 10th point completes
- **THEN** the call raises `pulsim.Cancelled` with
  `point_index == 10`
- **AND** any partial results are NOT silently returned (the
  exception is the only failure mode; no half-populated
  ndarray escapes).

#### Scenario: Cancel thermal convolution
- **GIVEN** a `compute_temperature` over a 1 s, 1 µs-step power
  trace (10⁶ samples)
- **WHEN** Python passes a `should_continue` that returns
  `False` after the 5000-th sample
- **THEN** the call raises `pulsim.Cancelled` with
  `chunk_index ∈ [5, 6]` (the 5th or 6th 1000-sample chunk).

#### Scenario: should_continue=None preserves prior behavior
- **GIVEN** an existing script that calls
  `pulsim.compute_dc_op(builder, ...)` without `should_continue`
- **WHEN** the script runs on the post-change build
- **THEN** behavior is identical to the pre-change
  implementation (same iterations, same numeric result, no
  Cancelled exception)
- **AND** the wall-clock time is within ±2 % of the pre-change
  baseline on the same fixture (the cancellation check
  introduces no measurable overhead when disabled).

### Requirement: PI-PWM Closed-Loop Binding Helper

The `pulsim.control` module SHALL expose a
`bind_pi_to_switch(builder, *, pi, measured, setpoint, switch,
freq, t_start=0.0)` factory that packages a PI controller and a
PWM-driven switch into a `ClosedLoop` dataclass exposing the
`switch_fn`, `step_observer`, and per-tick history lists required
by `pulsim.simulate(...)`.

The factory SHALL:
- accept `switch` as either a device name (resolved through
  `CircuitBuilder.switch_index_of` when named lookups are
  available) or an integer index,
- throttle the controller's `update()` call to once per PWM
  period (`T_PWM = 1.0 / freq`),
- preserve the controller's existing semantics
  (`pi.update(setpoint=…, measured=…, dt=T_PWM)`),
- expose the resulting duty trace as a list of
  `(t_seconds, duty_unit)` tuples on
  `ClosedLoop.duty_history`,
- expose the per-tick controller error as
  `ClosedLoop.error_history`.

`ClosedLoop` SHALL be a frozen dataclass with the following
fields:
- `switch_fn: Callable[[float], SwitchStateMask]`
- `step_observer: Callable[[float, np.ndarray], None]`
- `duty_history: list[tuple[float, float]]`
- `error_history: list[tuple[float, float]]`

#### Scenario: Wrap a buck closed-loop in one call
- **GIVEN** a buck circuit built via `CircuitBuilder` with a
  MOSFET `"Q1"`, an output node `"vout"`, and a
  `PIController(Kp=0.08, Ki=40.0, output_min=0.05,
  output_max=0.95)`
- **WHEN** Python calls
  ```
  loop = pulsim.control.bind_pi_to_switch(
      builder,
      pi=pi,
      measured=lambda x: x[builder.node_id_of("vout")],
      setpoint=5.0,
      switch="Q1",
      freq=10e3,
  )
  res = pulsim.simulate(builder, t_end=20e-3, dt=2e-6,
                        switch_fn=loop.switch_fn,
                        step_observer=loop.step_observer)
  ```
- **THEN** the simulation completes successfully
- **AND** `np.mean(res.v("vout")[-1000:])` is within ±5 % of
  `5.0` V (V_in = 12 V → ideal duty ≈ 0.4167)
- **AND** `loop.duty_history` has at least one entry per PWM
  period in the simulated window
- **AND** the final entry of `loop.duty_history[-1][1]` is
  within ±10 % of the ideal duty `5.0 / 12.0`.

#### Scenario: Composing multiple closed loops
- **GIVEN** a dual-output buck with two independent PI loops
  bound to switches `"Q1"` and `"Q2"` and setpoints `5.0` V
  and `3.3` V respectively
- **WHEN** Python calls
  ```
  res = pulsim.simulate(
      builder, t_end=20e-3, dt=2e-6,
      closed_loops=[loop_a, loop_b],
  )
  ```
- **THEN** the simulation completes successfully
- **AND** both rails reach steady-state within their respective
  ±5 % tolerances over the last 2 ms of the run
- **AND** `loop_a.duty_history` and `loop_b.duty_history` evolve
  independently (each has its own entry per PWM period; no
  entries are missed because of composition).

#### Scenario: Rejecting conflicting callback wiring
- **GIVEN** a caller that passes both `closed_loops=[loop]` and an
  explicit `switch_fn=custom_fn` to `simulate(...)`
- **WHEN** the call is made
- **THEN** `simulate(...)` raises `ValueError`
- **AND** the message explicitly mentions both `closed_loops` and
  `switch_fn` (and `step_observer` if also set) as mutually
  exclusive.

#### Scenario: Histories track per-cycle updates
- **GIVEN** a closed-loop run over `t ∈ [0, 10 ms]` with
  `freq = 10 kHz` (i.e., 100 PWM cycles in the window)
- **WHEN** the run completes
- **THEN** `len(loop.duty_history)` is in `[99, 101]` (allowing
  one cycle of throttle slack at start/end)
- **AND** every entry's first element (timestamp) is
  monotonically non-decreasing
- **AND** the timestamps span at least `[0, 9.5 ms]`.

#### Scenario: Duty callable variant for half-bridge complementary pair
- **GIVEN** a half-bridge with switches `"Q_HIGH"` and `"Q_LOW"`
  (no dead-time for this test) driven by a single PI controller
- **WHEN** Python calls
  ```
  duty_get, observer, history = pulsim.control.bind_pi_to_duty_callable(
      builder, pi=pi, measured=..., setpoint=..., freq=10e3,
  )
  def switch_fn(t):
      mask = pulsim.SwitchStateMask(builder.num_switches)
      phase = (t % 100e-6) / 100e-6
      d = duty_get()
      mask.set(builder.switch_index_of("Q_HIGH"), phase < d)
      mask.set(builder.switch_index_of("Q_LOW"),  phase >= d)
      return mask
  res = pulsim.simulate(builder, t_end=10e-3, dt=1e-6,
                        switch_fn=switch_fn, step_observer=observer)
  ```
- **THEN** the simulation completes successfully
- **AND** `Q_HIGH` and `Q_LOW` are mutually exclusive bit-wise in
  every step (their masks never both equal `True` at the same
  `t`).

### Requirement: Named Result Accessors

`SimulationResult` SHALL expose `v(name, t=None)`,
`i(name, t=None)`, and `power(device_name)` methods on the Python
wrapper that resolve a human node, branch, or device name into the
corresponding state-vector trace, without requiring the caller to
compute `node_id_of` / `branch_index_of` offsets or apply the
`num_nodes` shift for branch currents.

The `name` argument SHALL accept either a node name passed to
`CircuitBuilder.add_*` (resolved via `node_id_of` for `v`, or
`branch_index_of` for `i`), or a registered alias when alias
support lands separately. When `t=None` the method SHALL return
the full per-sample trace as a contiguous `numpy.ndarray`. When
`t` is an `int`, the method SHALL return a scalar `float64`. When
`t` is a slice or boolean mask, the method SHALL return the
corresponding subset with shape matching the slice semantics.

#### Scenario: Read node voltage by name
- **GIVEN** a transient run of a buck converter with a node named
  `"vout"`
- **WHEN** Python calls `result.v("vout")`
- **THEN** the returned ndarray equals
  `np.asarray(result.states)[:, builder.node_id_of("vout")]`
  element-wise
- **AND** has shape `(num_steps,)` and dtype `float64`.

#### Scenario: Read branch current by name
- **GIVEN** the same buck transient with an inductor named `"L1"`
- **WHEN** Python calls `result.i("L1")`
- **THEN** the returned ndarray equals
  `np.asarray(result.states)[:, builder.graph.num_nodes +
  builder.branch_index_of("L1")]` element-wise
- **AND** the sign convention follows the
  `add_inductor(name, from, to, …)` ordering: current is positive
  when flowing from the `from` terminal toward the `to` terminal.

#### Scenario: Single-step snapshot
- **GIVEN** a transient with 10 000 samples
- **WHEN** Python calls `result.v("vout", t=-1)`
- **THEN** the returned value is a scalar `float64` (not a 0-d
  ndarray)
- **AND** equals `result.states[-1, builder.node_id_of("vout")]`.

#### Scenario: Device power lookup
- **GIVEN** a transient that exercised a MOSFET `"Q1"`
- **WHEN** Python calls `result.power("Q1")`
- **THEN** the returned float equals
  `device_loss_summary(result, builder)["Q1"]["P_total"]`
  within floating-point precision.

#### Scenario: Unknown name produces typed error with suggestions
- **GIVEN** a builder with nodes `["vin", "sw", "vout", "gnd"]`
- **WHEN** Python calls `result.v("voutt")` (typo)
- **THEN** the call raises `pulsim.NameNotFoundError` (a subclass
  of `KeyError`)
- **AND** the exception's `suggestions` attribute equals
  `["vout"]`
- **AND** the exception's `kind` attribute equals `"node"`
- **AND** the exception's `name` attribute equals `"voutt"`.

### Requirement: Builder Device-Name Index Lookups

`CircuitBuilder` SHALL expose `branch_index_of(name)`,
`switch_index_of(name)`, and `devices()` methods that let callers
look up state-vector indices and enumerate registered devices
without re-counting `add_*` call order.

`branch_index_of(name)` SHALL return the zero-based offset of the
named branch's current within the post-node section of the state
vector (i.e., the value `i` such that `state_idx == num_nodes + i`
holds for the branch's current variable).

`switch_index_of(name)` SHALL return the zero-based bit position
of the named switching device in the `SwitchStateMask` produced
by `switch_fn(t)`. It SHALL raise `KeyError` if `name` refers to
a non-switching device (resistor, capacitor, source, …), with a
message that names the device's actual kind.

`devices()` SHALL return an ordered list of
`DeviceInfo(name, kind, terminals)` tuples covering every device
the builder has accepted, in `add_*` call order. `kind` is a
lowercase string identifying the device family
(`"resistor" / "capacitor" / "inductor" / "diode" / "mosfet" /
"igbt" / "switch" / "voltage_source" / "current_source" /
"transformer" / …`). `terminals` is the ordered list of node
names the device is wired to.

#### Scenario: PWM lookup by device name
- **GIVEN** a builder with `add_mosfet_with_body_diode("Q1", "vin", "sw", …)`
  as the only switching branch
- **WHEN** Python calls `builder.switch_index_of("Q1")`
- **THEN** the returned value equals `0`.

#### Scenario: Multiple switches enumerate in call order
- **GIVEN** a builder with calls
  ```
  add_mosfet_with_body_diode("Q1", "vin", "sw", …)
  add_mosfet_with_body_diode("Q2", "sw", "gnd", …)
  ```
- **WHEN** Python calls `builder.switch_index_of("Q1")` and
  `builder.switch_index_of("Q2")`
- **THEN** the values equal `0` and `1` respectively
- **AND** `builder.graph.num_switches == 2`.

#### Scenario: Non-switching device raises with kind info
- **GIVEN** a builder with a resistor `"R1"` and a MOSFET `"Q1"`
- **WHEN** Python calls `builder.switch_index_of("R1")`
- **THEN** the call raises `KeyError`
- **AND** the message contains both `"R1"` and the device's kind
  string `"resistor"`.

#### Scenario: Enumerate registered devices
- **GIVEN** a builder with calls (in this order)
  ```
  add_voltage_source("V1", "vin", "gnd", 12.0)
  add_mosfet_with_body_diode("Q1", "vin", "sw", …)
  add_inductor("L1", "sw", "vout", 220e-6)
  ```
- **WHEN** Python calls `builder.devices()`
- **THEN** the returned list equals
  ```
  [DeviceInfo("V1", "voltage_source", ["vin", "gnd"]),
   DeviceInfo("Q1", "mosfet", ["vin", "sw"]),
   DeviceInfo("L1", "inductor", ["sw", "vout"])]
  ```
- **AND** the list order matches the `add_*` call sequence.

#### Scenario: Branch-index round-trip with state vector
- **GIVEN** an inductor `"L1"` with
  `builder.branch_index_of("L1") == 3` and
  `builder.graph.num_nodes == 5`
- **WHEN** Python computes
  `np.asarray(result.states)[:, 5 + 3]`
- **THEN** the resulting ndarray is element-wise equal to
  `result.i("L1")`.

### Requirement: Switched Diode Forward Drop Parameter

`CircuitBuilder.add_diode` SHALL accept `V_f` (keyword, default 0.0),
and `components()` SHALL report it in the diode's `params`. `res.i`,
`device_loss_summary` and `device_thermal_summary` SHALL compute a PWL
diode's current as `g_on·(v − V_f)` while ON and `g_off·v` while OFF;
the loss summary SHALL report `V_f` and its `P_avg` SHALL include
`V_f·i`. Loss windows SHALL still add up to the whole run.
`add_bridge_rectifier` SHALL accept `V_f` (default 0.0) and pass it as
each diode's drop, with its `V_th` default unchanged.

#### Scenario: Loss includes the drop
- **GIVEN** 10 A forced through `g_on = 20 S`, `V_f = 0.7 V`
- **WHEN** `device_loss_summary` is evaluated
- **THEN** the diode's `P_avg` is 12.0 W and `res.i` reads 10 A

#### Scenario: Thermal and loss summaries agree
- **WHEN** both summaries run on a `V_f > 0` circuit
- **THEN** their conduction energies are equal

### Requirement: Three-Phase VSI Freewheel Diode Drop

`add_three_phase_vsi(V_f=0.7)` SHALL pass `V_f` to each freewheel diode
as its forward drop (BREAKING: it was the turn-on threshold), with a new
`V_th` keyword (default 0.0) as the threshold.

#### Scenario: VSI diode loss contains V_f·I_avg
- **GIVEN** the VSI with `R_d = 50 mΩ`, `V_f = 0.7`
- **WHEN** the freewheel diode carries an inductor current
- **THEN** its `P_avg` equals `V_f·i_avg + R_d·i_rms²` within 1e-4 on
  `auto`, and within 1e-2 on pwl at `dt = 2 µs` (measured 4.5e-3: the
  gate-edge flip steps are trapezoids of their end powers, while
  `i_avg` and `i_rms` integrate them as a current ramp)

#### Scenario: No sharing below V_f
- **GIVEN** a half bridge with dead time, `R_on·|i| < V_f`
- **WHEN** the diode's parallel switch is gated on
- **THEN** the diode carries less than 1e-6 A and conducts only during
  the dead time

### Requirement: Engine-Independent Control Composition

`simulate()` SHALL resolve `closed_loops`, `step_observer`,
`controller_period` and `switch_fn` once, before choosing an engine,
into one plan: a combined gate function, a list of tick sources with
their periods, and a list of every-step observers. Both the fixed-step
and the variable-step paths SHALL consume that plan. Gate functions
SHALL be merged with `make_combined_switch_fn`. Any number of closed
loops SHALL be accepted with or without a user `switch_fn`.

#### Scenario: Two closed loops without dt
- **GIVEN** two bucks sharing a source, each with a `ClosedLoop`
  (20 kHz and 2 kHz)
- **WHEN** `simulate(b, 10e-3, closed_loops=[la, lb])` is called
- **THEN** it completes on the variable-step engine, the loops tick 200
  and 20 times (it raised `TypeError` before)

#### Scenario: A loop next to a user gate function
- **WHEN** one closed loop drives one switch and a user `switch_fn`
  drives another, with no `dt`
- **THEN** the run completes and both switches follow their drivers

### Requirement: Controller Period Honoured or Refused

`simulate(controller_period=T)` SHALL schedule `step_observer` at the
tick instants of period `T` on every engine that accepts observers, and
SHALL raise on the engines that do not. It SHALL NOT be ignored. A
`step_observer` without a period SHALL remain an every-step callback on
the fixed-step engine and SHALL remain refused on the variable-step
engine. `result.control_tick_counts` SHALL list the ticks fired per
source in registration order.

#### Scenario: Honoured on the fixed-step engine
- **WHEN** `simulate(b, 2e-3, dt=1e-6, step_observer=obs,
  controller_period=1e-4)` runs
- **THEN** `obs` is called 20 times and
  `result.control_tick_counts == [20]`

#### Scenario: Every-step observer is unchanged
- **WHEN** the same call is made without `controller_period`
- **THEN** `obs` is called once per step, as before

#### Scenario: Refused where observers are not supported
- **WHEN** `controller_period` and `step_observer` are passed with
  `engine='dsed'`
- **THEN** the call raises and names `step_observer`

### Requirement: SPICE Piecewise-Linear Diode Import

The SPICE importer SHALL map a diode model that sets any of `Ron`,
`Roff` or `Vfwd` to the PWL switched diode:
`add_diode(g_on = area/Ron, g_off = area/Roff, V_th = 0, V_f = Vfwd)`.
It SHALL NOT create a smooth Newton diode for such a model. The
refusals for reverse breakdown (`Vrev`, `Rrev`, `Revilimit`) and for
parameter sets that mix the piecewise-linear and the junction
parameters SHALL remain.

#### Scenario: Imported diode drops Vfwd plus Ron·i
- **GIVEN** a netlist with `.model DX D(Ron=0.05 Roff=1Meg Vfwd=0.7)`
  and a diode using it
- **WHEN** it is imported and 10 A are forced through the diode
- **THEN** the branch kind is `StoredKind.Diode`, its parameters are
  `g_on = 20 S`, `g_off = 1e-6 S`, `V_f = 0.7 V`, the voltage is 1.2 V
  and `device_loss_summary` reports 12.0 W

#### Scenario: Area scales the conductances
- **WHEN** the same diode is instantiated with `area = 2`
- **THEN** `g_on = 40 S` and `g_off = 2e-6 S`

#### Scenario: Breakdown is still refused
- **WHEN** the model also sets `Vrev=50`
- **THEN** the import raises an error naming the diode and `Vrev`

### Requirement: Composite Device V_F Keyword Is a Conduction Drop

`CircuitBuilder.add_mosfet` and `add_mosfet_with_body_diode` SHALL
document and apply `V_F` as the body diode's conduction drop (BREAKING:
it was the turn-on threshold). `add_mosfet_level1` and `add_igbt_level1`
SHALL accept `V_F` (keyword, default 0.7) for their body and freewheel
diodes. `components()` SHALL report `V_f = V_F` and `V_th = 0` for the
`<name>_body` and `<name>_fwd` branches, and `res.i`,
`device_loss_summary` and `device_thermal_summary` SHALL include the
`V_F·i` term for them. The YAML device types `mosfet`,
`mosfet_with_body_diode`, `mosfet_level1` and `igbt_level1` SHALL accept
`V_F` with the same meaning.

#### Scenario: Loss summary includes the drop
- **GIVEN** `add_mosfet_with_body_diode("Q", d, s, V_F=0.7,
  g_on_diode=20.0)` with the gate off and 10 A forced source to drain
- **WHEN** `device_loss_summary` is evaluated
- **THEN** `Q_body` reports `V_f = 0.7` and `P_avg = 12.0 W`, and
  `res.i("Q_body")` reads 10 A

#### Scenario: Level-1 keyword
- **WHEN** `add_mosfet_level1("M", d, s, g, K, V_T, V_F=1.0)` is
  called
- **THEN** `components()` lists `M_body` with `V_f = 1.0` and
  `V_th = 0.0`

#### Scenario: YAML
- **WHEN** a netlist declares `type: mosfet_with_body_diode` with
  `V_F: 0.7` and is run with 10 A forced through the body diode
- **THEN** the diode drops 0.710 V

#### Scenario: Zero drop
- **WHEN** `add_mosfet(..., V_F=0.0)` is used in the forced-current
  circuit with the gate off
- **THEN** `v_SD = 0.010 V`

### Requirement: Unified Per-Component Electrothermal Telemetry in Python
Python bindings SHALL expose a unified per-component electrothermal telemetry surface in `SimulationResult`.

#### Scenario: Access per-component losses and temperatures
- **WHEN** Python runs a transient simulation with electrothermal options
- **THEN** `SimulationResult` exposes per-component entries keyed by component identity
- **AND** each entry includes both loss and temperature fields with deterministic schema and ordering

#### Scenario: Thermal-disabled entry shape remains stable
- **WHEN** a component has no enabled thermal port
- **THEN** the component entry still includes thermal fields
- **AND** thermal status is explicit (`thermal_enabled=false`) with deterministic default values

### Requirement: Backward-Compatible Summary Surfaces
Python bindings SHALL keep existing `loss_summary` and `thermal_summary` surfaces while introducing unified per-component telemetry.

#### Scenario: Existing tooling reads legacy summaries
- **WHEN** Python tooling continues to consume `loss_summary` and `thermal_summary`
- **THEN** behavior remains backward compatible
- **AND** aggregate values remain consistent with reductions of the unified per-component telemetry

### Requirement: Path-Aware Sweep Helper

The Python package SHALL expose
`pulsim.sweep.sweep_path_aware(builder, param_name, values,
t_end, dt, ...)` — a drop-in replacement for the legacy
`pulsim.sweep.sweep(...)` that exploits
`PwlStateSpaceCache.refactor_parametric` to amortise the
`analyze + factorize` cost across every sweep point.

The helper SHALL build a single `PwlStateSpaceCache` upfront,
then iterate `values` calling
`cache.refactor_parametric([param_name], [v])` between
simulation runs. The return value SHALL be a `SweepResult`
with the same shape as the legacy `sweep(...)` so callers can
swap APIs without restructuring downstream code.

If `pool.columns_affected_by_param(param_name)` returns empty
(parameter unknown to the pool, or the user passed a parameter
that drives a topology change rather than a value change), the
helper SHALL emit a `RuntimeWarning` and SHALL transparently
route to the legacy `sweep(...)` codepath, preserving
correctness at the cost of speed.

A multi-parameter overload `sweep_path_aware_nd(builder,
params_dict, t_end, dt, ...)` SHALL accept either a Cartesian
product of values per parameter or a callable that yields
parameter tuples (for Monte Carlo).

#### Scenario: Single-parameter sweep gives 10×+ speedup
- **GIVEN** a buck `CircuitBuilder` with `L_out` registered as
  a builder-time parameter
- **WHEN** `pulsim.sweep.sweep_path_aware(builder, "L_out",
  np.linspace(50e-6, 200e-6, 1000), t_end=10e-3, dt=100e-9)`
  is called
- **AND** the equivalent `pulsim.sweep.sweep(builder, "L_out",
  ...)` (legacy) call is timed for comparison
- **THEN** the path-aware version completes in at least 10×
  less wall time than the legacy version (verified by the
  benchmark suite on the captured Apple Silicon hardware)
- **AND** the per-sweep-point output waveforms match the legacy
  results within $10^{-9}$ on every state-vector entry

#### Scenario: Unknown parameter triggers fallback with warning
- **GIVEN** a builder with no parameter named `"flux_linkage"`
- **WHEN** `sweep_path_aware(builder, "flux_linkage", [1.0, 2.0,
  3.0], t_end=1e-3, dt=1e-6)` is called
- **THEN** a `RuntimeWarning` is emitted naming the unknown
  parameter
- **AND** the call still returns a valid `SweepResult`
  (computed via the legacy `sweep(...)` internally)
- **AND** the wall time is comparable to a direct legacy
  `sweep(...)` call (no speedup, but no regression either)

### Requirement: Path-Aware Monte Carlo Helper

The Python package SHALL expose
`pulsim.sweep.monte_carlo_path_aware(builder,
params_distributions, n_samples, t_end, dt, ...)` — a drop-in
replacement for `pulsim.sweep.monte_carlo(...)` that uses the
parametric-refactor path.

The helper SHALL draw `n_samples` parameter tuples from the
provided distributions, build the cache once, then for each
sample call `cache.refactor_parametric(all_params,
drawn_values)` followed by `run_transient(...)`. The return
value SHALL be a `MonteCarloResult` (existing structure) with
the same shape as the legacy variant.

Numerical equivalence with the legacy variant SHALL hold:
mean / variance / percentile KPIs derived from the two
variants on the same sampling seed SHALL match to at least
5 significant digits.

#### Scenario: 1000-sample Monte Carlo gives 25×+ speedup
- **GIVEN** a buck builder with `R_DS_on ~ Normal(20mΩ, 5mΩ)`
  and `L_out ~ Uniform(95µH, 105µH)` registered as Monte Carlo
  parameters
- **WHEN** `monte_carlo_path_aware(builder, {...},
  n_samples=1000, t_end=10e-3, dt=100e-9, seed=42)` is called
- **AND** the equivalent `monte_carlo(builder, {...}, ...,
  seed=42)` (legacy) is timed
- **THEN** path-aware completes in at least 25× less wall time
- **AND** the mean output voltage across the 1000 samples
  matches the legacy mean to 5 significant digits
- **AND** the 95th-percentile output voltage matches similarly

### Requirement: Native Default Switch Schedule

When `simulate()` is called without a `switch_fn`, it SHALL drive the
engine with a C++ constant schedule holding the same default mask it
used before, and SHALL NOT install a Python callable in the step loop.
The module SHALL expose `make_constant_switch_fn(mask)` returning a
`SwitchSchedule`. Warnings about undriven controlled switches SHALL be
unchanged.

#### Scenario: No Python call per step
- **GIVEN** a passive RLC circuit and no `switch_fn`
- **WHEN** `simulate(builder, t_end=..., dt=...)` runs
- **THEN** the step loop makes no Python call and the states equal the
  goldens

#### Scenario: Same mask as before
- **GIVEN** a circuit with controlled switches and no `switch_fn`
- **WHEN** it is run on the fixed engine and on `engine="trbdf2"`
- **THEN** the switch-state record is the one the Python default
  produced, and the same warning is emitted

### Requirement: Zero-Copy Sample Times

`SimulationResult.times` SHALL be a read-only one-dimensional NumPy
array that views the result's own buffer, with the result as its base.
Its values SHALL equal the sample times previously returned as a list.

#### Scenario: Access cost independent of length
- **GIVEN** a result with 100 000 samples
- **WHEN** `res.times` is read twice
- **THEN** no copy of the sample times is made and
  `res.times.base` is the result object

#### Scenario: Read-only view
- **WHEN** code assigns to `res.times[0]`
- **THEN** NumPy raises, and `res.times.copy()` is writable

### Requirement: Run Counters In The Result

`SimulationResult.counters` SHALL return a mapping from counter name to
integer for the run that produced the result. For a fixed-step run it
SHALL contain `switch_fn_calls`, `segment_searches` and
`rollback_snapshots`.

#### Scenario: Counters readable from Python
- **WHEN** `res = simulate(builder, t_end=1e-3, dt=1e-6)` completes
- **THEN** `res.counters["switch_fn_calls"]` is an `int` and equals the
  number of solve times of the run plus a constant that does not depend
  on the number of steps

### Requirement: Lazy Import Of The Scope GUI Stack

`import pulsim` SHALL NOT import `pulsim.scope`, pyqtgraph or a Qt
binding. `pulsim.LiveScope` SHALL be resolved on first attribute
access; when pyqtgraph is not installed that access SHALL raise an
`AttributeError` whose message names the optional dependency, so that
`hasattr(pulsim, "LiveScope")` is `False` as it is today. `pulsim.scope` SHALL
remain the plotting function before and after `LiveScope` is resolved,
and `from pulsim.scope import LiveScope` SHALL keep working.

#### Scenario: GUI stack not loaded at import
- **GIVEN** a fresh interpreter with pyqtgraph installed
- **WHEN** `import pulsim` completes
- **THEN** neither `"pyqtgraph"` nor `"pulsim.scope"` is in
  `sys.modules`

#### Scenario: LiveScope on demand
- **WHEN** code reads `pulsim.LiveScope`
- **THEN** the class is returned and `"pyqtgraph"` is now in
  `sys.modules`
- **AND** `callable(pulsim.scope)` is still true

#### Scenario: Missing optional dependency
- **GIVEN** an environment without pyqtgraph
- **WHEN** code reads `pulsim.LiveScope`
- **THEN** an `AttributeError` naming pyqtgraph is raised,
  `hasattr(pulsim, "LiveScope")` is `False`, and every other `pulsim`
  attribute works

### Requirement: Step-Loop Callback Report

Every result returned by `simulate()` SHALL carry
`step_loop_python_callbacks`, a tuple of the names of the Python
callables that were installed in the engine's step loop for that run.
The tuple SHALL be empty when the step loop was fully native, and SHALL
be `("unknown",)` when the engine branch cannot determine it.

#### Scenario: Native run
- **GIVEN** a circuit driven by a `SwitchSchedule` and no observer
- **WHEN** `simulate()` returns
- **THEN** `res.step_loop_python_callbacks == ()`

#### Scenario: Python switch function
- **GIVEN** `switch_fn=lambda t: mask`
- **WHEN** `simulate()` returns
- **THEN** `"switch_fn"` is in `res.step_loop_python_callbacks`

#### Scenario: Every engine reports
- **WHEN** the same native circuit is run with each engine that
  `simulate()` can dispatch to
- **THEN** each result has the attribute

### Requirement: Component Descriptor Enumeration
The `CircuitBuilder` Python binding SHALL expose a `components()`
method returning a list of descriptor dicts — one per device added
through any `add_*` call. The list order SHALL match the insertion
order so that consumers (renderer, exporter, future GUI) get a stable
iteration.

#### Scenario: Enumerate components of a buck circuit
- **WHEN** the user constructs a buck circuit via the six
  `b.add_*()` calls
- **AND** calls `b.components()`
- **THEN** the returned list has length 6
- **AND** each entry is a dict with the keys `name`, `kind`, `nodes`,
  `params` and `branch_id`

#### Scenario: Stable iteration order
- **WHEN** a circuit is built and `components()` is called twice
- **THEN** the two lists are equal element-by-element

#### Scenario: Component kind is a canonical string
- **WHEN** the user inspects `components()` entries
- **THEN** `entry["kind"]` is one of the canonical strings: `"resistor"`,
  `"capacitor"`, `"inductor"`, `"voltage_source"`, `"current_source"`,
  `"pwm_voltage_source"`, `"sine_voltage_source"`,
  `"pulse_voltage_source"`, `"switch"`, `"diode"`,
  `"nonlinear_diode"`, `"mosfet_level1"`, `"igbt_level1"`, `"vcvs"`,
  `"transformer"`, `"saturable_inductor"`

#### Scenario: Component params dict
- **WHEN** the user reads `entry["params"]` for a resistor
- **THEN** the dict contains the key `"R_ohms"` (or the canonical
  parameter name documented for that kind) mapping to a float

### Requirement: Graph Branch Enumeration
The `Graph` Python binding SHALL expose a `branches` property
returning a list of branch dicts, each with the keys `id`, `from_`,
`to` and `kind`, where `kind` is a value of the enum
`pulsim._pulsim.BranchKind` (not re-exported as `pulsim.BranchKind`).

#### Scenario: Branches of a 2-component circuit
- **WHEN** a circuit has been built with one voltage source and one
  resistor
- **AND** the user reads `b.graph.branches`
- **THEN** the returned list has exactly 2 entries
- **AND** the first entry's `kind == pulsim._pulsim.BranchKind.Source`
- **AND** the second entry's `kind == pulsim._pulsim.BranchKind.PassiveLinear`

#### Scenario: BranchKind enum values
- **WHEN** the user inspects `pulsim._pulsim.BranchKind`
- **THEN** at least the values `Source`, `PassiveLinear`, `Switch`,
  `Nonlinear` are present
- **AND** each value compares equal to itself and is iterable via
  the standard `pybind11` enum API

### Requirement: Position Hint Accessors
The `CircuitBuilder` Python binding SHALL expose a
`node_position_hint(node_id)` method returning a string role hint and
a `position_hints()` method returning the full hint dict. V0 of this
change MAY return `"internal"` for every non-ground node and the
ground role for the ground node; future work can refine the
classification.

#### Scenario: Ground node is hinted as ground
- **WHEN** the user calls
  `b.node_position_hint(b.graph.ground())`
- **THEN** the returned string equals `"ground"`

#### Scenario: Default hint for unrecognized roles
- **WHEN** the user calls `b.node_position_hint(some_node_id)` for a
  node that has no explicit hint registered
- **THEN** the returned string equals `"internal"`

#### Scenario: position_hints returns a dict
- **WHEN** the user calls `b.position_hints()`
- **THEN** the result is a `dict[int, str]` mapping every node ID
  used in the circuit to its current hint

