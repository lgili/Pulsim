# Performance Tuning

Pulsim is fast by default — the PWL state-space cache pre-factors
every reachable switch configuration into a sparse LU once, then
the transient loop is one back-substitution per step. Most circuits
just work. This guide is for the cases that don't.

## Build-time knobs

Set these on the CMake configure line; details in
[build-system.md](build-system.md).

| Flag | Default | Effect |
|---|---|---|
| `CMAKE_BUILD_TYPE=Release` | — | Always required for benchmarking. |
| `PULSIM_ENABLE_LTO` | `ON` (Release) | Link-time optimization; 10–20 % wins on the heavy templated code. Auto-disabled for Linux Python wheels (pybind11 TLS interaction). |
| `PULSIM_ENABLE_NATIVE` | `OFF` | Adds `-march=native -mtune=native`. Don't ship binaries built with this. |
| `PULSIM_ENABLE_PGO_GENERATE` / `..._USE` | `OFF` | Two-pass profile-guided optimization; comments in `CMakeLists.txt` explain the workflow. |
| `PULSIM_USE_HYPRE` | `ON` | Optional AMG backend for very large systems. |

## Runtime knobs

All on `SimulationOptions`:

```python
import pulsim as p

opts = p.SimulationOptions(t_start=0.0, t_end=1e-3, dt=1e-6)

# Nonlinear-device refresh (Newton iteration on top of the cached LU
# when a smooth-blend diode / MOSFET / IGBT / saturable inductor is in
# the circuit) is automatic; ``enable_nonlinear_refresh`` is deprecated
# and removed in 4.0, so do not set it.

# Newton solver tolerances + iteration cap.
opts.max_newton_iterations = 50
opts.tol_newton_dx  = 1e-9       # |Δx|∞ termination (absolute)
opts.tol_newton_res = 1e-9       # |F(x)|∞ termination (absolute)
# Not a speed knob, and not a way past a Newton abort: loosening them
# has produced silently wrong operating points (docs/gotchas.md (e)).

# Globalization strategies (off by default; turn on for stiff
# converters that diverge from a cold start).
opts.enable_newton_line_search = True   # Armijo backtracking
opts.enable_newton_lm = True            # Levenberg-Marquardt trust region

# Event splitting — a gate edge (schedules with next_edge_after), a
# source jump or a diode crossing inside a fixed-dt step splits it
# there (needs the restart rule). Buck at T/100 (3.1.0, 30 ms,
# median of 7): same rows, +15 % wall time over the restart rule alone;
# second order for edges off the grid. Both are on by default in
# p.simulate(...) since 3.0; a bare SimulationOptions keeps them off.
opts.discontinuity_restart = True
opts.enable_substep_state_correction = True

# Event-detection iteration cap.
opts.max_event_iterations = 32
```

The ``p.simulate(...)`` ergonomic wrapper accepts each of these as
a keyword argument (`discontinuity_restart=False` restores 2.x's fixed
engine):

```python
res = p.simulate(
    b, t_end=1e-3, dt=1e-6,
    enable_newton_line_search=True,
    discontinuity_restart=True,
    enable_substep_state_correction=True,
    max_newton_iterations=50,
)
```

## Loop counters

`res.counters` (fixed engine) reports what the step loop did:
`switch_fn_calls` (one per step, plus one per extra solve time of a
retry or split sub-step), `segment_searches` (segment lookups; the loop
reuses the last segment while the mask and the cache generation are
unchanged, so it counts mask changes between solves, plus one), and
`rollback_snapshots` (0 when `max_dt_halvings=0` and neither the
restart rule nor the split is on). Prefer a C++ schedule
(`make_pwm_switch_fn`, `make_constant_switch_fn`, ...) over a Python
callable: the callback is one GIL round-trip per step.

## Cache + scaling

The PWL cache lives on `PwlStateSpaceCache(graph, pool).build(dt)`.
Key properties:

- **One sparse LU per reachable switch combination.** A buck with
  one switch + one diode = 4 combinations, all 4 factored once at
  setup. The transient loop never touches a sparse solver again
  for linear circuits.
- **Lazy expansion.** Combinations not reached in the simulation
  are never factored. Cold-start cost ≈ (num reached configs) ×
  (single LU cost).
- **Event-dt solves.** Sub-step event correction solves at
  interpolated fractions of `dt` (and TR-BDF2 solves every stage)
  through a table of reusable event solvers, one per mask, bounded by
  the same byte budget as the segments; a new `dt` is an in-place,
  allocation-free numeric refactor (`J = G + (1/dt)·C` on a shared
  symbolic analysis), never a permanently cached factor.

For circuits with many switches (3-φ VSI with 6 IGBTs has 64
reachable states; PFC + boost cascade can have hundreds), the
cache can become memory-heavy. In lazy mode the cache is
LRU-bounded to a byte budget (default 1 GiB) — least-recently
solved masks are evicted and transparently rebuilt on re-visit.
Profile with `cache.num_built_segments()` and
`cache.segment_cache_bytes()`; tune with
`cache.set_segment_budget_bytes(n)` (`0` disables eviction), and read
`cache.metrics().segment_evictions` to see whether the budget is
actually binding.

> **Sample these between runs, not during one.** `num_built_segments`
> and `segment_cache_bytes` walk the segment map, which lazy builds
> and evictions mutate — and `run_transient` releases the GIL, so a
> monitor thread polling them mid-run races with that mutation. The
> `metrics()` counters are atomic and are safe to read live.

Bounding output memory is usually the bigger lever on a long run:
`simulate(..., store_every=m)` records every m-th step on a uniform
`m·dt` grid, cutting the result buffer by m.

## Parallel sweeps

`p.sweep(..., parallel=True)` / `p.monte_carlo(..., parallel=True)` pick
a backend from the first job (`backend="auto"`): threads when its step
loop is native, processes when it calls Python. Threads have no start-up
cost and need nothing to pickle; each worker process pays a full
`import pulsim` and pickles its arguments, which made an 8-job buck sweep
27× slower than serial in the 2026-11 review. So for speed, drive the
switches with the native schedules (`make_pwm_switch_fn`,
`make_dead_time_pwm_pair_fn`, …) and keep Python out of the step loop;
check `res.step_loop_python_callbacks == ()` on one run.
`backend="process"` restores separate processes when `builder_factory`
or `kpi_fn` is not thread-safe. `import pulsim` no longer loads the
LiveScope GUI stack (pyqtgraph / Qt); it is imported on first use of
`pulsim.LiveScope`.

## DC operating-point seeding

A converter that doesn't converge from `x=0` often converges from
its DC OP. Two ways to ask:

```python
# 1) p.simulate(...) flag
res = p.simulate(b, t_end=..., dt=..., start_from_dc_op=True)

# 2) Explicit, and ask which rung answered
from pulsim import compute_dc_op
report = []
x0 = compute_dc_op(b, t_eval=0.0, report=report)
print(report[0].summary())
```

Since v2.0 you rarely pick a strategy: `"auto"` walks the cascade
until one rung answers, and the common case never leaves rung 1.

| `strategy=` | What it varies | Reach for it when |
|---|---|---|
| `"naive"` | nothing | you want the diagnostic, not an answer |
| `"gmin_step"` | a conductance from every node to ground, 1e-2 S → 1e-12 S by decades | the matrix pivots badly, or Newton has no basin from `x = 0` |
| `"source_step"` | every independent source amplitude, 0 → nominal (`SourceStepConfig.n_steps`) | multiple Newton basins |
| `"pseudo_trans"` | an artificial `dx/dt = -F` | resistive-nonlinear problems with no MNA constraint rows |
| `"settle"` | nothing — it runs a real transient (`SettleConfig`) | the steady state is a *switching average*, which no DC solve can find |
| `"auto"` (default) | the first four, in order | always |

Both homotopy rungs warm-start from the previous solve and bisect
when a step turns out to be too wide. `gmin=0` disables the 1e-12 S
conductance floor if you need the un-augmented system exactly.

See [gotchas.md](gotchas.md) for the failure modes each one addresses.

## Profiling

The C++ side has no internal profiling hooks — the kernel is
header-only and any allocation or branch happens inline. To measure:

- **Wall-clock per simulation:** `time.perf_counter()` around
  `p.simulate(...)`.
- **Per-step cost:** wrap with a `step_observer` and instrument the
  callback (note: this re-enters Python per step, biasing the
  measurement; the C++ path via `MixedDomainBlockChain` is the
  measurement-quality option).
- **Compiler-level**: `samply`, `perf`, or Instruments.app on macOS.
  The hottest function tends to be `pwl::Cache::solve_at`.

## Common pitfalls

- **`dt` too small.** Pulsim doesn't enforce `dt ≪ τ_min`. If `dt`
  is below `1e-9` you're paying for sub-nanosecond sampling and
  Newton accuracy with no physical reason. 10 % of the smallest
  rise/fall time is usually enough.
- **`dt` too large.** Sub-step event correction patches some
  inaccuracy, but a `dt` that misses the entire ON portion of a
  PWM pulse will lose duty cycle. Sample at ≥ 20 points per
  switching period.
- **Sat-inductor + nonlinear refresh.** Saturable magnetics are
  stamped per Newton iteration by both transient engines; no flag is
  needed (`enable_nonlinear_refresh` is deprecated).
- **Smooth diode + Newton.** Hard-edge `IdealDiode` (PWL `g_on` /
  `g_off`) doesn't need Newton; the smooth-blend variant
  (`IdealDiodeParams(blend_width=...)`) does; the kernel stamps it
  without a flag.

## Benchmarks

The `benchmark_compile_time` custom target (`PULSIM_BUILD_BENCHMARKS=ON`
configure) times a clean rebuild of the heaviest test binary
(`pulsim_layer5_v4_tests` — Newton in run_transient). Useful when
auditing a kernel-header change for compile-time regressions.

There's no in-tree wall-clock harness for transient simulation yet
— individual test binaries time themselves with
``BENCHMARK("…") { … }`` macros from Catch2.

## Long-simulation stress suite

`python/tests/test_long_simulation_stress.py` runs multi-second workloads
(1 s of a 100 kHz buck on every engine, 1.5 s of a closed-loop buck with
junction-temperature coupling, resume chains through pickle, a bounded
memory check). The long cases sit behind the `examples` marker:

```bash
PULSIM_RUN_EXAMPLES=1 pytest python/tests/test_long_simulation_stress.py -m examples
```

Expected wall time on an Apple M-series laptop (3.1.0, 2026-12): about 19 s for the
16 long cases (the 1e7-step pwl runs take ~2.5 s each); the default run of
the same file takes about 3 s. These are indications, not checks: the suite
asserts no timing.
