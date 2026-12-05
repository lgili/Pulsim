# parameter-sweep Specification

## Purpose
TBD - created by archiving change add-monte-carlo-parameter-sweep. Update Purpose after archive.
## Requirements
### Requirement: Parameter Sweep API
The library SHALL provide a parameter sweep facility supporting Cartesian, Monte Carlo, Latin Hypercube, Sobol, and Halton sampling.

#### Scenario: Cartesian sweep
- **GIVEN** a sweep with `parameters = {"vin": [36, 48, 60], "rload": [5, 10]}`
- **WHEN** the sweep runs
- **THEN** 6 simulations execute (3×2 cartesian product)
- **AND** each result is paired with its parameter combination

#### Scenario: Monte Carlo sweep with normal distribution
- **GIVEN** `parameters = {"l_value": Distribution.normal(mean=47e-6, std=4.7e-6, n=1000)}`
- **WHEN** the sweep runs with seed=42
- **THEN** 1000 simulations execute with seeded i.i.d. samples
- **AND** the sample mean is within 1σ/√n of the configured mean

#### Scenario: Latin Hypercube sampling
- **GIVEN** `parameters = LatinHypercube({"l": ..., "c": ..., "r": ...}, n=200, seed=42)`
- **WHEN** the sweep runs
- **THEN** 200 samples cover the joint space with reduced variance vs i.i.d.
- **AND** repeat with seed=42 yields identical sample matrix

### Requirement: Reproducible Sweep Identity
A sweep SHALL be reproducible: identical inputs (seed, parameter spec, circuit factory, metric list) produce identical sample matrices and metric matrices.

#### Scenario: Reproducibility hash
- **GIVEN** two sweep invocations with identical inputs
- **WHEN** both runs complete
- **THEN** the metric matrices are bit-identical
- **AND** the run-identifier hashes match

### Requirement: Parallel Execution Backends
The library SHALL provide `serial`, `joblib`, and `dask` executors with declarative selection.

#### Scenario: Joblib executor scaling
- **GIVEN** a sweep of 100 samples on a 4-core machine
- **WHEN** `executor="joblib", n_workers=4` is specified
- **THEN** wallclock time approaches `single_run_time * 100 / 4` within 30% overhead
- **AND** results are independent of execution order

#### Scenario: Failure isolation
- **GIVEN** a sweep where 5 samples fail convergence
- **WHEN** the sweep completes
- **THEN** the 95 successful samples produce metrics
- **AND** the 5 failures are captured in `SweepResult.failed` with reason and parameters

### Requirement: GPU Backend for PWL Sweeps
The library SHALL support a GPU-batched executor restricted to PWL state-space mode when topology shape is identical across samples.

#### Scenario: GPU sweep on PWL buck
- **GIVEN** 10000 samples of a PWL-mode buck (only parameter values vary, topology shape fixed)
- **WHEN** `executor="gpu"` is specified
- **THEN** the sweep runs in ≤10× the time of an equivalent CPU joblib sweep
- **AND** numerical agreement with CPU is within 1e-6 per metric

#### Scenario: GPU fallback
- **GIVEN** a sweep where parameter values lead to different topology shapes
- **WHEN** `executor="gpu"` is requested
- **THEN** the sweep falls back to CPU joblib with a warning
- **AND** the warning identifies the constraint violation

### Requirement: Metric Extraction Library
The library SHALL provide a metric extraction layer covering steady-state value, peak, RMS, THD, settling time, efficiency, and custom callables.

#### Scenario: Steady-state metric on RC
- **GIVEN** an RC circuit with step input
- **WHEN** `Metric.steady_state("vout", t_window=(0.99 * tstop, tstop))` is applied
- **THEN** the returned value matches analytical steady state within 0.1%

#### Scenario: THD metric on inverter output
- **GIVEN** an inverter producing 50 Hz fundamental with harmonics
- **WHEN** `Metric.thd("v_phase_a", fundamental_freq=50)` is applied
- **THEN** the returned THD matches FFT-based reference within 1%

### Requirement: Sweep Result Aggregation
The `SweepResult` SHALL expose pandas/xarray export, percentile queries, and failed-sample inspection.

#### Scenario: Percentile query
- **GIVEN** a 1000-sample MC result on `efficiency`
- **WHEN** `result.percentile("efficiency", q=5)` is called
- **THEN** the 5th percentile efficiency is returned
- **AND** can be used in yield gating

#### Scenario: Pandas export
- **WHEN** `result.to_pandas()` is called
- **THEN** a DataFrame with one row per sample and columns `param_*` + `metric_*` is returned

### Requirement: Thread Backend For Native-Callback Sweeps

`sweep` and `monte_carlo` SHALL accept `backend="auto"`, `"thread"` or
`"process"` (default `"auto"`), applied when `parallel=True`. With
`"auto"` they SHALL run the first job in the calling thread and SHALL
run the remaining jobs on a thread pool when that job's result reports
no Python callable in the step loop, and on a process pool otherwise.
Results SHALL be ordered by job index and SHALL be identical to those
of sequential execution on every backend. On the thread backend a job
that raises SHALL be recorded in `SweepResult.failed` and SHALL NOT
stop the other jobs. `SweepResult.backend` SHALL name the backend that
ran (`"serial"`, `"thread"` or `"process"`).

#### Scenario: Native schedule selects threads
- **GIVEN** a `builder_factory` for a buck and a `switch_fn` built by
  `make_pwm_switch_fn`
- **WHEN** `sweep(..., parallel=True, n_workers=4)` runs 8 jobs
- **THEN** `result.backend` is `"thread"`
- **AND** every KPI array is `np.array_equal` to the one from
  `parallel=False`

#### Scenario: Python callback keeps processes
- **GIVEN** the same sweep with `switch_fn` a Python lambda
- **WHEN** it runs with `parallel=True`
- **THEN** `result.backend` is `"process"`

#### Scenario: Backend can be forced
- **WHEN** the sweep is run with `backend="process"` and a native
  schedule, and with `backend="thread"` and a Python callback
- **THEN** `result.backend` is `"process"` and `"thread"` respectively
  and the KPIs equal the sequential ones

#### Scenario: Failure isolation on threads
- **GIVEN** a sweep of 8 jobs in which job 3 raises
- **WHEN** it runs on the thread backend
- **THEN** `result.failed` contains index 3 with its message and the
  other seven jobs have KPIs

#### Scenario: Seeded Monte Carlo is backend-independent
- **WHEN** `monte_carlo(..., seed=42, parallel=True)` is run with each
  backend
- **THEN** the sample arrays and the KPI arrays are identical across
  backends

