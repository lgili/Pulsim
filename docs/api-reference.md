# Python API reference

This page is a one-stop reference for the `pulsim` Python module. Everything here is also exposed in C++ under `pulsim::*` — the Python surface mirrors the C++ API.

## Module overview

```python
import pulsim as p

# High-level entry point.
p.simulate(builder, t_end, dt, **kwargs) -> SimulationResult

# Builder.
p.CircuitBuilder()
  .add_voltage_source(...)
  .add_current_source(...)
  .add_pwm_voltage_source(...)
  .add_sine_voltage_source(...)
  .add_pulse_voltage_source(...)
  .add_resistor(...)
  .add_capacitor(...)
  .add_inductor(...)
  .add_transformer(...)            # linear coupled-inductor pair, no core
  .add_inductor_coupling(...)
  .add_ideal_transformer(...)      # v_s = n v_p, i_p = -n i_s
  .add_saturable_transformer(...)  # leakage + ideal + gapped-core magnetising branch
  .add_saturable_inductor(...)
  .add_gapped_core_inductor(...)
  .add_saturable_inductor_table(...)
  .add_hysteretic_core_inductor(...)   # Jiles-Atherton, solved in the Newton loop
  .add_multi_winding_transformer(...)   # N windings, no ceiling
  .add_saturable_transformer_n(...)     # N secondaries on one gapped core
  .add_diode(...)
  .add_shockley_diode(...)
  .add_switch(...)
  .add_mosfet(...)
  .add_mosfet_with_body_diode(...)
  .add_mosfet_level1(...)
  .add_igbt(...)
  .add_igbt_level1(...)
  .add_vcvs(...)
  .add_vccs(...) / .add_cccs(...) / .add_ccvs(...) / .add_gyrator(...)
  .add_sine_current_source(...) / .add_pulse_current_source(...)
  .add_pwl_current_source(...)        # table i(t)

# Topology / device handles.
p.Graph, p.DevicePool, p.SwitchStateMask

# Cache + simulation.
p.PwlStateSpaceCache, p.SimulationOptions, p.SimulationResult,
p.CommutationEvent, p.run_transient

# Nonlinear diode params.
p.IdealDiodeParams

# YAML loader.
p.load_yaml_string, p.load_yaml_file, p.LoadedCircuit

# Source-helper factories.
p.make_pwm_switch_fn
p.make_dead_time_pwm_pair_fn
p.make_spwm_pair_fn
p.ThreePhaseLegIndices, p.make_three_phase_spwm_fn
p.make_phase_shift_full_bridge_fn
p.make_combined_switch_fn
```

## `simulate(builder, t_end, dt, **kwargs)`

The one-call high-level API (proposal #3.3). Builds the PWL cache, derives a default `switch_fn`, constructs `SimulationOptions`, runs the transient.

| Arg | Type | Default | Meaning |
|---|---|---|---|
| `builder` | `CircuitBuilder` or `LoadedCircuit` | required | The populated builder, or a `LoadedCircuit` from the YAML loader (then `t_end`, `dt`, `t_start` and `store_every` default to its `simulation:` block; see *YAML loader*). |
| `t_end` | `float` | required with a builder | End time, seconds; must be greater than `t_start` (a `ValueError` otherwise). |
| `dt` | `float` or `None` | `None` | Fixed time step, seconds. Passing it selects the fixed-step `pwl` engine; omit it to let `engine='auto'` pick the engine and step. |
| `t_start` | `float` | `0.0` | Start time. |
| `switch_fn` | `Callable[[float], SwitchStateMask]` | all closed | Switch driver. |
| `b_extra_fn` | `Callable[[float], list[float]]` | `None` | Per-step addend to the residual F = J·x + b. An entry e on a voltage source's row gives v(+) − v(−) = V − e (write −v to add v); on a node row it draws a current e out of the node. Index rows with `pool.branch_var_id_for_source(id, graph)` / `node_id_of` AFTER the last `add_*`: a branch row is `num_nodes + k` and moves when a node is added. `fn.next_jump_after = lambda t: ...` declares its jumps; `fn.interpolate_between_steps = True` declares it linear between the grid instants (a value a `step_observer` sets every step): `pwl` then reads it at the step ends only and uses the line between them inside a step (restart stages, split pieces). Not both. `pwl` only, and kept for a sum only when every part declares it; otherwise a `pulsim.SourceTermWarning` says it is not applied. The first step of a run, of a resumed run and of each `Simulation.run_until` chunk reads by calls. |
| `start_from_dc_op` | `bool` | `False` | Seed initial state from DC OP. |
| `enable_nonlinear_refresh` | `bool` or `None` | `None` | `None`: the kernel stamps the Newton devices when the circuit has any. `True` forces the static chain. `False` on a circuit with a smooth / Shockley diode, MOSFET or IGBT raises `UnsupportedError` (it used to simulate them as open circuits). |
| `max_newton_iterations` | `int` or `None` | `None` (50) | Newton iteration cap (`pwl`, `trbdf2`). `0` is deprecated: it warns and means 50. |
| `max_event_iterations` | `int` or `None` | `None` (engine default) | Event-iteration cap. |
| `allow_implicit_segments` | `bool` or `None` | `None` | `engine='exact'` only. A segment the exact kernel cannot step raises `UnsupportedError('dsed', feature)` with `feature` the failed rule (`'source'`: a `b_extra_fn`; `'cost'`: a stiff, near-defective mode; `'extraction'`: the extractor rejected the circuit) unless `True`, which integrates it numerically. Refused by name on other engines. |
| `engine` | `str` | `'auto'` | `'auto'`, `'pwl'`, `'trbdf2'` or `'exact'`. `'exact'` is the canonical name of the event-driven exact engine and `'dsed'` its alias: one engine, bit-identical runs; `result.engine_used` and every refusal's `engine` field read `'dsed'` (the capability-table column) until the default flip. |
| `interp_tol` | `float` or `None` | `None` (1e-3) | `engine='trbdf2'` only. The stage-point interpolation test: a TR-BDF2 step is rejected and retaken smaller when its trapezoidal stage lies farther than `interp_tol·S + atol` from the chord between the step's ends, on any node voltage or branch current (`S`: the largest `\|value\|` the node voltages, or the branch currents, of that unknown's connected part of the circuit have reached). It resolves the commutation of a switch node with no capacitance, which the truncation estimate cannot see. `0` switches it off (not the step control before 3.2: a mode change's probe still commits by backward Euler). `integrator='esdirk43'` tests its stage at `c = 1/2`, only after a gate edge whose probe moved the states. `res._trbdf2_stats['n_interp_rejects']` counts its rejects, `['n_interp_standdowns']` (split `_jump` / `_floor` / `_newton`) the spans it stood down over. Exemptions, cost and measurements: [solvers](solvers.md#variable-step-transient-engine-enginetrbdf2). Refused by name on the other engines. |
| `edge_limits` | `bool` or `None` | `None` (False) | `engine='trbdf2'` only; opt-in (on 13 of the 113 shipped references the added right limits moved derived readings away from `engine='dsed'`, a Shockley-diode clamp by kilovolts; see [known limitations](known-limitations.md)). `True` stores the right limit of every gate edge, including a linear circuit's (whose restart solves none), of a start settle that changed the mode and of a chatter break's decision, so `res.right_limit_index`, `pulsim.with_event_limits(res)` and `res.avg` read the state just after each event (see [solvers](solvers.md#event-instants-and-both-limits-on-every-engine)). `False`/`None`: the records before 3.2; `True` costs up to 4.4 % of the wall time of a shipped PWM run with thousands of edges. Refused by name on the other engines, which always store their events' right limits. |
| `strict_event_iterations` | `bool` | `False` | `pwl`. `True` raises when a step's diode iteration exceeds `max_event_iterations` instead of keeping the last consistent solve with a warning (`res.event_iteration_breaches`). |
| `max_dt_halvings` | `int` or `None` | `None` (6) | `pwl`. A step that fails at `dt` is retaken as up to 2^n sub-steps (`res.dt_retries`); `0` disables the retry. |
| `voltage_sanity_factor` | `float` or `None` | `None` (100) | Every engine. Warns (`implausible_voltage`) when a node voltage exceeds this many times what the sources explain. |
| `auto_regularize` | `bool` or `None` | `None` (True) | Every engine. Ties floating subnets to ground through 1 GΩ on the run's copy and says so; `False` keeps the error. |
| `enable_newton_line_search` / `enable_newton_lm` | `bool` or `None` | `None` (off) | `pwl`, `trbdf2`. Line-search damping / Levenberg–Marquardt fallback for a Newton solve. |
| `discontinuity_restart` | `bool` or `None` | `None` (True; not under `mmc_arms`) | `pwl`. Restart the integration at each switching event. |
| `enable_substep_state_correction` | `bool` or `None` | `None` (follows `discontinuity_restart`) | `pwl`. Split a step at a commutation inside it. |
| `split_snap` | `float` or `None` | `None` (1e-6; 2.1.0: 0.01) | `pwl`. Band, as a fraction of `dt`, inside which a split edge snaps to the grid point. |
| `on_impulse` | `str` | `'record'` | Every engine. `'record'` records an impulsive re-initialisation in `res.reinit_records`; `'warn'` also warns; `'error'` raises `UnsupportedError(feature='impulse')`. |
| `device_path` | `str` or `None` | `None` (`'interface'`) | `pwl`, `trbdf2`. Which code stamps the Newton devices; `'legacy'` is deprecated (removed in 4.0). |
| `inductor_freeze_di_max`, `inductor_abs_clamp` | `float` or `None` | `None` (off) | `pwl`. Post-solve guards that overwrite an inductor's current (freeze a larger jump, then clamp its magnitude); each firing is in `res.inductor_guard_actions`. |
| `progress` | `bool`, `int` or `str` | `False` | Every engine. `True` prints every 10 %, an int every N %, `'bar'` an ASCII bar. |
| `initial_state` | array or `None` | `None` (the circuit's ICs) | Every engine. The state vector to start from. |
| `live_stream` | `NativeLiveStream` or `None` | `None` | `pwl`, `trbdf2`. Receives the stored rows as the run goes. |
| `mmc_arms` | list or `None` | `None` | `pwl`. MMC arm blocks driven by the fixed-step observer / `b_extra` pair. |
| `on_cache` | callable or `None` | `None` | `pwl`. `hook(cache)` called with the run's PWL cache; may return an `(observer, b_extra)` pair (an electro-thermal loop that refactors resistances mid-run). |
| `control_tick` | `str` | `'state'` | Every engine. A controller samples the state at its own tick instant; `'label'` is deprecated (removed in 4.0). |

The other keywords (`rtol`, `atol`, `dt_init`, `integrator`, `store_every`, `recorders`, `output_rtol`, `dt_out`, `undriven`, …) are described in `help(pulsim.simulate)`; the engines that honour each are in `pulsim.option_capabilities()`.

`pulsim.exact_route(builder, t_end, switch_fn=None, **kw)` runs the
circuit on `engine='exact'` and classifies every mask it visits as
exact-eligible or not (add-exact-propagator-strategy D11, report only —
`'auto'` does not read it): `{"exact": bool, "reason": ..., "segments":
[{"mask", "exact", "reason", "device", "kind", "detail", "tier",
"n_segments"}, ...]}`. Reasons: `'device'` (a device with no linear / PWL
law, named), `'source'` (a user `b_extra_fn`; sine, PWM and pulse sources are exact),
`'extraction'` (coupled inductors, a capacitor loop, an inductor
cut-set), `'cost'` (the mask's propagator outside its accuracy tiers).
The same rows ride on every exact run as `result.exact["segments"]`, with
`result.exact["auto_would_route"]`: `True` when every visited mask was
exact (what `'auto'` would route to exact; report only, read by nothing).

Returns a `SimulationResult` with parallel arrays:
- `result.times` — `list[float]`. With a fixed `dt`: length `floor((t_end − t_start) / dt) + 1`, or that divided by `store_every` (rounded up) when decimation is on. Without one the grid is **variable-step** and the spacing is not uniform — average with [the time-weighted helpers](#statistics-over-a-result-time-weighted), not `.mean()`.
- `result.states` — read-only `numpy.ndarray` of shape
  `(num_steps, pool.state_size(graph))`. A **zero-copy view** over the
  kernel's contiguous sample buffer (v2.0): indexing, slicing,
  iteration and `np.asarray` behave as before, but access is O(1)
  instead of rebuilding a list of per-sample arrays. Call `.copy()`
  for a writable array.
- `result.num_steps()` — convenience accessor.
- `result.states_bytes` — bytes held by the sample buffer.

Pass `simulate(..., store_every=m)` — or set it on a
`SolverOptions` bundle, on a raw `SimulationOptions`, or as
`simulation.store_every` in YAML — to record only every m-th
step. The solver still integrates at `dt`; the recorded grid stays
strictly uniform at `m · dt`, and memory drops by the same factor.
`opts.expected_sample_count()` reports what a run will store.
What the engine records in the loop sees every step and does not
depend on `m`: `commutation_events`, `reinit_records`, and an in-loop
`Recorder(windows=...)` (its averages, RMS and integrals). What is
computed afterwards from the stored rows would alias with the
switching (a 1 µs buck at `m = 10` read its switch node at −0.020 V
for 11.977 V), so on `engine='pwl'` with `m > 1` `res.avg`, `res.rms`,
`res.integral`, `res.minmax`, `device_loss_summary`,
`steady_state_stats`, `with_event_limits`, `analyze_harmonics` and
`core_loss_jiles_atherton` (every helper given the result) refuse (`UnsupportedError`,
`feature='store_every'`; `res.store_every` says `m`). Helpers given only
arrays (`time_average(t, y)`, `time_rms(t, y)`) cannot know the run was
decimated and read the rows as they are. `res.at` and `res.v()` /
`res.i()` read the stored rows themselves (sample-based). `engine='trbdf2'` keeps both rows around
every mode change when it decimates, so its stored-row integrals are
the chord over single-mode intervals (a buck's switch loss within
0.02 % at `m = 10`) and are not refused.

Every keyword is checked against the engine the run lands on before
anything is solved: honoured, or refused with `UnsupportedError`
(`feature` = the keyword). `pulsim.option_capabilities()` returns the
option x engine table ([known limitations](known-limitations.md#option-capability-matrix)).
Every pulsim error derives from `pulsim.PulsimError` and keeps its
standard base (`ValueError`, `RuntimeError`, `KeyError`).

## `Simulation(circuit, options)` — the kernel run object

```python
import pulsim as p
c = b.build()               # b: a CircuitBuilder; c: an immutable pulsim.Circuit
sim = p.Simulation(c, p.RunOptions(t_end=2e-4, dt=2e-7, engine="pwl"))
sim.set_switch_fn(p.make_pwm_switch_fn(50e3, 0.4, 0, 1))
first = sim.run_until(1e-4)                    # split run ...
rest = sim.run()                               # ... equals one run
print(sim.plan, sim.diagnostics)
```

The constructor plans the run: preflight ties on its own copy (the
caller's circuit is unchanged), routing (`plan['engine']`,
`plan['route_reasons']`), the option and device refusals. `RunOptions`
fields are the `simulate()` keywords; `None` means "not set" and the
default comes from one kernel table (`sim::Defaults`). Attachments:
`set_switch_fn`, `add_tick(period, fn, offset=0.0)`, `set_source_term`,
`set_step_observer` and `set_tick_before` (`pwl`), `set_live_ring`,
`set_cancel`, `set_initial_state`; `cache` is the run's PWL cache (built
on first use); `snapshot()` / `restore()` continue a run exactly.
Engines `'pwl'` and `'trbdf2'` — `simulate()` itself runs them through
this object; `'exact'` is refused, and so are C blocks unless
`controls_composed=True` says the attachments drive them (use
`simulate()`, which composes them). Invalid values raise
`pulsim.OptionsError` (`.option`).

## `CircuitBuilder`

Top-level fluent builder. Stores a `Graph` (topology) + `DevicePool` (per-device parameters) + an internal node-name → node-id map.

### Node accessors

| Method | Returns | Notes |
|---|---|---|
| `b.node(name)` | `int` | Get-or-create. `"gnd"`, `"GND"`, `"0"` all map to `Graph.ground()`. |
| `b.node_id_of(name)` | `int` | Throws if name doesn't exist. |
| `b.graph` | `Graph` | The underlying topology. |
| `b.pool` | `DevicePool` | The underlying parameter pool. |
| `b.num_branches` | `int` | Branch count. |

### Nominal values

| Method | Notes |
|---|---|
| `b.set_nominal(name, value, *, through=None)` | Declares the magnitude of one unknown: a node (`"out"` / `"v(out)"`) or a device state (`"L1"` / `"i(L1)"`). `engine='pwl'` then passes its transient Newton step test per unknown at `tol_newton_dx * max(1, nominal)` (the nominal capped at 10x the largest magnitude of its kind in the iterate, voltages by voltages and currents by currents; one warning per run names a nominal above 10x the largest value its kind reached in the run's converged solves). Refused: a value outside 1e-30 .. 1e30 (`OptionsError`); ground, an unknown name, a name that is both a node and a device (`NetlistError`); the residual tests, the DC operating point and `dsed` are unchanged. With nominals declared `pwl` also passes a step that moves a weakly held island's nodes together when the island's summed current balance cannot tell the iterates apart (`res.newton.nominal_island_accepts`), and `trbdf2` / `integrator='esdirk43'` judge each capacitor voltage and inductor current at `atol * nominal + rtol * max|y|`. The raw kernel entries (`run_transient`, `run_transient_with_chain`, `run_transient_trbdf2`) do not read nominals and warn when the circuit declares any. Nothing declared: every engine runs bit for bit as before. See [Scaling and units](scaling-and-units.md) and [Declaring nominal values](domains.md#declaring-nominal-values). |
| `b.nominal_of(name)` / `circuit.nominal_of(name)` | The declared value, or `None` (a derived nominal is not a declaration). |
| `circuit.nominal_tables()` | `(nu, rho)`, what the engines use, per unknown and per row: the declared values, and for a node without one the largest nominal declared on a node of its unit that it reaches through devices (not through ground). Empty when nothing is declared. |
| `pulsim.NominalWarning` | The category of every warning about nominals (a `UserWarning`): `warnings.simplefilter("error", pulsim.NominalWarning)`. |
| `pulsim.suggest_nominals(b)` | Proposed values with reasons; applies nothing. |

### Source devices

| Method | Signature |
|---|---|
| `add_voltage_source` | `(name, n_pos, n_neg, V)` |
| `add_current_source` | `(name, n_pos, n_neg, I)` |
| `add_pwm_voltage_source` | `(name, n_pos, n_neg, v_high, v_low, frequency, duty, phase=0)` |
| `add_sine_voltage_source` | `(name, n_pos, n_neg, v_dc, v_amplitude, frequency, phase=0)` |
| `add_pulse_voltage_source` | `(name, n_pos, n_neg, v_initial, v_pulsed, t_start, pulse_width, period=0, rise_time=0, fall_time=0)` |
| `add_vcvs` | `(name, in_pos, in_neg, out_pos, out_neg, gain)` |
| `add_vccs` | `(name, in_pos, in_neg, n_pos, n_neg, gm)` — `gm·(V(in_pos) − V(in_neg))` leaves at `n_pos` |
| `add_cccs` | `(name, control, n_pos, n_neg, gain)` — `gain·i(control)` leaves at `n_pos` |
| `add_ccvs` | `(name, control, out_pos, out_neg, rm)` — `V(out_pos) − V(out_neg) = rm·i(control)` |
| `add_gyrator` | `(name, p1_pos, p1_neg, p2_pos, p2_neg, g)` — `i1 = g·v2`, `i2 = −g·v1`, both into the `_pos` terminals; a `C` on one port is `C/g²` of inductance on the other |
| `add_sine_current_source` | `(name, n_pos, n_neg, i_dc, i_amplitude, frequency, phase=0)` |
| `add_pulse_current_source` | `(name, n_pos, n_neg, i_initial, i_pulsed, t_start, pulse_width, period=0, rise_time=0, fall_time=0)` |
| `add_pwl_current_source` | `(name, n_pos, n_neg, t, i, periodic=False)` — linear between knots, `i[0]` before `t[0]`, `i[-1]` after (or repeated with period `t[-1] − t[0]`) |

Every current source (DC, sine, pulse, table, `vccs`, `cccs`) drives a
positive value OUT of `n_pos` into the circuit: 10 mA into 1 kΩ from
`n_pos` to ground reads +10 V, and `res.i` of the source reads +10 mA.
`control` names a branch added earlier that carries a current unknown:
a voltage source of any kind (a 0 V one is the usual sense element), an
inductor, a VCVS, a CCVS or an ideal-transformer secondary; the current
is positive from that branch's first node to its second. `res.i` covers
the new kinds; `res.i(gyrator, port=1)` gives port 1 (port 2 by default).
A `ccvs` is a voltage source: `res.i` is its branch current, positive
from `out_pos` through it to `out_neg`.

All seven run on `pwl`, `trbdf2`, `dsed` and the DC operating point (a
waveform source at its `t = 0` value); the AC sweep takes the four
controlled ones, and the waveform current sources, being independent,
add no AC excitation. `trbdf2` lands on table knots and pulse corners.

### Passive devices

| Method | Signature |
|---|---|
| `add_resistor` | `(name, n_pos, n_neg, R_ohms)` |
| `add_capacitor` | `(name, n_pos, n_neg, C_farads, c0=None)` |
| `add_inductor` | `(name, n_pos, n_neg, L_henries, i0=None)` |
| `add_transformer` | `(name, p_from, p_to, s_from, s_to, L_p, L_s, k=1.0)` — a LINEAR coupled-inductor pair: the magnetising inductance is folded into `L_p` and `M`, there is no core, and nothing in it can saturate |
| `add_inductor_coupling` | `(name_a, name_b, k)` — couple two existing linear inductors |
| `add_ideal_transformer` | `(name, p_from, p_to, s_from, s_to, n)` — `v_s = n·v_p`, `i_p = −n·i_s`, `n = N_s/N_p`; transforms DC (put a magnetising inductance across the primary if the real device has one). `i(name)` is the secondary current |
| `add_saturable_transformer` | `(name, p_from, p_to, s_from, s_to, N_p, N_s, Ae, le, lg, mu_r0=2000, B_sat=0.35, L_leak_p=0, L_leak_s=0)` — T-model: per-winding leakage, ideal `n`, and ONE magnetising branch whose `λ(i)` comes from the gapped core (`N_p` turns, area `Ae` [m²], path `le` [m], TOTAL gap `lg` [m], initial `μ_r`, `B_sat ≡ μ₀M_s` [T]). `i(name + ".m")` is the magnetising current referred to the primary. Below the knee it equals `add_transformer` with `L_p = L_leak_p + L_m`, `M = n·L_m`, `L_s = n²·L_m + L_leak_s` |
| `add_gapped_core_inductor` | `(name, n_pos, n_neg, N, Ae, le, lg, mu_r0=2000, B_sat=0.35, knots=128)` — saturable inductor from core geometry; `λ(i)` generated by sweeping the core field through `B = μ₀(H + M_s·tanh(H/H₀))`, `H₀ = M_s/(μ_r0−1)`, with the exact slope at every knot |
| `add_saturable_inductor` | `(name, n_pos, n_neg, L_0, I_sat, L_residual=0)` — the analytic law `L(i) = L_res + (L_0−L_res)/(1+(i/I_sat)²)`, `λ(i) = L_res·i + (L_0−L_res)·I_sat·atan(i/I_sat)` |
| `add_hysteretic_core_inductor` | `(name, from_node, to_node, N, Ae, le, lg, Ms, a, alpha, c, k, substeps_min=8, M0=0)` — the Jiles-Atherton parameters `Ms, a, alpha, c, k` passed flat (C++ takes them as one `ja` struct; Python: `pulsim.add_hysteretic_inductor(builder, name=…, from_node=…, to_node=…, params=JilesAthertonParams, N_turns=…, l_m=…, A_core=…, l_gap=0, M0=0)`) — Jiles-Atherton hysteresis INSIDE the Newton loop: `M` integrated from the committed `(H_n, M_n)` to the `H` that Ampère with the gap fixes for the trial current, exact `L = dλ/di` in the Jacobian, branch direction held per step. Replaces the observer (`make_hysteretic_inductor_observer`, now refusing by name), whose EMF was sign-inverted and unstable above `q = L_M/(dt(R+2L_0/dt)) ≈ 0.5`. `HystereticInductor.bh_loop(res)` replays the kernel's integrator on the current trace |
| `add_saturable_inductor_table` | `(name, n_pos, n_neg, i_knots, lambda_knots)` — measured `(i, λ)` pairs for `i ≥ 0` from the origin, strictly increasing; odd-extended, monotone-cubic between knots, linear beyond the last |
| `add_multi_winding_transformer` | `(name, windings=[(from, to, L), …], k_matrix=[[…]])` — N-winding linear coupled-inductor transformer, **no ceiling** (the old `[2, 6]` was an argument check with nothing behind it). Couplings that are not realisable — an inductance matrix that is not positive definite, e.g. `k12 = k13 = 1` with `k23 < 1` — are refused by name |
| `add_saturable_transformer_n` | `(name, p_from, p_to, N_p, L_leak_p, secondaries=[(s_from, s_to, N_s, L_leak_s), …], Ae, le, lg, mu_r0=2000, B_sat=0.35)` — the saturable transformer with any number of secondaries: one gapped-core magnetising branch `name.m` on the primary and one ideal transformer `name.s<k>` per secondary, `n_k = N_k/N_p` |

### Switches + diodes

| Method | Signature |
|---|---|
| `add_switch` | `(name, n_pos, n_neg, g_on, g_off)` |
| `add_diode` | `(name, anode, cathode, g_on, g_off, V_th=0, V_f=0)` — binary switched diode; `V_f` is the forward drop while ON (PSIM's diode voltage drop: `v = V_f + i/g_on`), `V_th` the turn-on threshold (effectively `max(V_th, V_f)`), not a drop |
| `add_nonlinear_diode` | **retired** — raises `RetiredDeviceError`: its law sources power for `0 < v < V_F0` (−1.39 A out of the anode at +0.636 V). Use `add_diode(..., V_f=)` or `add_shockley_diode`. `allow_non_passive=True` builds the legacy device (test fixtures only); YAML `type: nonlinear_diode` needs `allow_non_passive: true` |

### Nonlinear actives

| Method | Signature |
|---|---|
| `add_mosfet` | `(name, drain, source, R_on=1e-3, R_off=1e9, body_diode=True, V_F=0.7)` — linear switch model PLUS an anti-parallel body diode `<name>_body`, ON by default; `V_F` is its conduction drop (`v_SD = V_F + i/1e3 S`). Both are switching branches, so each `add_mosfet` takes **two** bits of the `SwitchStateMask`; use `builder.switch_index_of(name)` |
| `add_mosfet_with_body_diode` | `(name, drain, source, R_on=1e-3, R_off=1e9, V_F=0.7, g_on_diode=1e3, g_off_diode=1e-9)` — `V_F` is the body diode's conduction drop (`v_SD = V_F + i/g_on_diode`) |
| `add_mosfet_level1` | `(name, drain, source, gate, K, V_T, lambda_=0.02, kappa=15.0, with_body_diode=True, V_F=0.7)` — `V_F` is the body diode's conduction drop |
| `add_igbt` | `(name, collector, emitter, R_on=1e-2, R_off=1e9)` (linear) |
| `add_igbt_level1` | `(name, collector, emitter, gate, V_CE_sat=1.5, R_CE_sat=0.05, V_T=5.0, kappa=10.0, v_knee=0.01, with_fwd=False, tau_tail=0.0, k_tail=0.0, V_F=0.7)` — `V_F` is the freewheeling diode's conduction drop |

## `DevicePool`

Opaque parameter store. Most methods are not exposed to Python — you go through `CircuitBuilder`. Exceptions:

| Method | Returns | Use case |
|---|---|---|
| `has_nonlinear_devices()` | `bool` | Alias of `requires_newton()`: any kind the capability table (`pulsim.engine_capabilities()`) marks NewtonStatic / NewtonStateful. |
| `requires_static_refresh()` | `bool` | Any smooth / Shockley diode, MOSFET or IGBT (the kernel then builds the static Newton chain). |

## Source-helper factories

All return a `Callable[[float], SwitchStateMask]` ready for `switch_fn=`.
Every factory takes `num_switches` — the mask size — and switch *bit
indices*. Get both from the builder rather than counting by hand:
`builder.graph.num_switches` and `builder.switch_index_of("Q1")`. Bits
follow the builder-call order of every switching branch, body diodes
included, so a hard-coded index silently moves when a device is added
or reordered. All non-driven bits stay OFF; diode bits are set by event
detection.

### `make_pwm_switch_fn(frequency, duty, switch_idx, num_switches, phase=0)`

Single-bit PWM. Sets bit `switch_idx` ON for the first `duty · T` of each period.

```python
pwm = p.make_pwm_switch_fn(100e3, 0.5, b.switch_index_of("Q1"), b.graph.num_switches)
```

### `make_dead_time_pwm_pair_fn(frequency, duty, hs_switch_idx, ls_switch_idx, num_switches, dead_time, phase=0)`

Complementary half-bridge with anti-shoot-through dead-time.

### `make_spwm_pair_fn(carrier_frequency, modulation_frequency, modulation_index, hs_switch_idx, ls_switch_idx, num_switches, dead_time, carrier_phase=0, modulation_phase=0, *, carrier="sawtooth")`

Sinusoidal modulation of the duty. `carrier="sawtooth"` (default) is trailing-edge
modulation: in each period, at position u, HS is on for u < duty − d and LS for
duty ≤ u < 1 − d (d = dead_time / period), so the outgoing switch turns off
`dead_time` early. `carrier="triangle"` is centre-aligned: HS is nominally on
for |u − 1/2| < duty/2, with `dead_time` carved half each side of both edges.
Both remove `dead_time` from each switch once per period. The carrier, not the
dead-time placement, sets an inverter's low/high freewheel-diode split: about
1.08 with the sawtooth and 1.00 with the triangle on an R-L load. The triangle
also gives lower current ripple (phase-current THD 1.61 % against 2.51 % on the
test VSI).

### `make_three_phase_spwm_fn(carrier_frequency, modulation_frequency, modulation_index, legs, num_switches, dead_time, modulation_phase=0, carrier_phase=0, *, carrier="sawtooth")`

Three-leg 2-level inverter, one carrier shared by the legs; `carrier` as in `make_spwm_pair_fn`. `legs = ThreePhaseLegIndices(hs_a, ls_a, hs_b, ls_b, hs_c, ls_c)` (positional; bit indices from `switch_index_of`).

### `make_phase_shift_full_bridge_fn(switching_frequency, phase_shift, leg_a_hs_idx, leg_a_ls_idx, leg_b_hs_idx, leg_b_ls_idx, num_switches, dead_time, carrier_phase=0)`

4-switch full-bridge ZVS phase-shifted modulation.

### `make_combined_switch_fn(num_switches, fns)`

Bit-wise OR of a list of switch_fn callables. Useful when you have an SPWM scheduler + an auxiliary low-frequency relay on the same mask.

## `SimulationOptions` / `SimulationResult`

```python
opts = p.SimulationOptions(t_start=0.0, t_end=1e-3, dt=1e-5)
opts.valid()                  # bool
opts.max_newton_iterations    # int (engine default if 0)
opts.max_event_iterations     # int
opts.tol_newton_dx            # float (absolute; per unknown x max(1, nominal) on pwl when nominals are declared)
opts.tol_newton_res           # float
opts.store_every              # int
```

`SimulationResult`:
- `result.times` — list[float]
- `result.states` — read-only 2-D `numpy.ndarray`, shape
  `(num_steps, state_size)` (zero-copy view)
- `result.commutation_events` — list[CommutationEvent] (event-detection details)
- `result.num_steps()` — int
- `result.step_loop_python_callbacks` — tuple naming the Python callables
  `simulate()` put in the step loop (`"switch_fn"`, `"b_extra_fn"`,
  `"step_observer"`, `"should_continue"`, `"closed_loops"`); `()` when the
  loop ran fully native (e.g. a `make_pwm_switch_fn` schedule)
- `result.control_tick_counts` / `result.control_tick_jitter_max` — ticks
  delivered per controller source, and the largest lateness on the `dt`
  grid
- `result.n_restart_steps` / `result.n_restart_factorizations` — SDIRK
  restart steps taken and the factorisations they caused, with
  `discontinuity_restart=True` (0 otherwise)
- `result.newton` — `NewtonCounters` of the run's Newton workspace
  (`pwl` / `trbdf2`): `solves`, `iterations`, `analyses`,
  `factorizations`, `partial_refactors`, `lm_attempts` and
  `iterations_per_solve` (the iteration count of every Newton call)
- `result.newton_roundoff_accepts` / `result.newton_roundoff_omega_max` /
  `result.newton_roundoff_row` — transient Newton solves accepted at row
  roundoff (row-wise backward error ≤ 8 eps) instead of aborting, the
  worst backward error and its MNA row (DC never accepts)

## Statistics over a result (time-weighted)

`result.times` is uniform only when you passed `dt`. Without one
(`engine='auto'`, the default, picks TR-BDF2) and on `engine='trbdf2'` /
`'dsed'`, the step controller packs samples around switching edges and
diode events — down to femtosecond steps after a turn-off — and
stretches them across the quiet stretches in between. Plain sample
statistics then weight each *sample* equally instead of each *second*.

Measured on an L–D–RC rectifier (20 V, 1 kHz sine; 111 µH, 2 Ω ‖ 10 µF),
average output over 2–3 ms:

| engine | samples | `v[t >= 2e-3].mean()` | `p.time_average(t, v, 2e-3)` |
|---|---:|---:|---:|
| `pwl`, `dt=2e-7` | 15001 | 6.3289 V | 6.3301 V |
| `trbdf2`, `dt=4e-6` (ceiling) | 1238 | **4.0117 V** | 6.3298 V |
| `auto`, no `dt` | 1411 | **4.6071 V** | 6.3300 V |

The engines agree; the sample mean does not. The same applies to
`np.sqrt((v**2).mean())`, and to slicing by index
(`v[int(0.7 * len(v)):]` is not "the last 30 % of the time").

```python
import pulsim as p

res = p.simulate(b, t_end=3e-3)                  # the rectifier above; variable-step

s = p.steady_state_stats(res, "o", t_from=2e-3)  # node, branch, or array
s.mean, s.rms, s.min, s.max, s.ripple_pp         # TimeStats

s = p.steady_state_stats(res, "Lc", last=1e-3)  # branch current, last period
p.time_average(res.times, res.v("o"), 2e-3, 3e-3)
p.time_rms(res.times, res.i("Lc"), t_from=2e-3)
t_w, v_w = p.time_window(res.times, res.v("o"), 2e-3, 3e-3)
```

| Function | Returns |
|---|---|
| `time_average(t, y, t_from=None, t_to=None)` | `(1/T) ∫ y dt` |
| `time_rms(t, y, t_from=None, t_to=None)` | `sqrt((1/T) ∫ y² dt)` |
| `time_window(t, y, t_from=None, t_to=None)` | samples inside the window, end points interpolated onto its edges |
| `steady_state_stats(result, what, *, t_from=, last=, t_to=None, kind=None)` | `TimeStats(mean, rms, min, max, ripple_pp, t_from, t_to)` |

What they do:

- **Integrate the piecewise-linear waveform through the samples
  exactly** — the curve a plot draws. Ramps and triangles come out
  exact; a sine converges as the square of the step.
- **Interpolate window edges** that fall between samples, so a window
  covers exactly `[t_from, t_to]`.
- **Repeated timestamps** (an event recorded on both sides of a jump)
  get zero weight, and the jump is kept: a window that *starts* on the
  event takes the post-jump value.
- **Refuse** (`ValueError`) an empty or reversed window, one that
  reaches outside the record, decreasing `t`, mismatched lengths, or
  NaN/inf inside the window. `steady_state_stats` also requires
  exactly one of `t_from=` / `last=`: averaging from `t = 0` would
  fold the start-up transient into a "steady-state" figure.

### Kernel recorders (`simulate(recorders=...)`)

The same arithmetic, computed by the kernel for probe expressions, per
declared window and per period, with both limits at events:

```python
rec = p.Recorder("bus", ["v(dp) - v(dn)", "v(dp,dn)*i(RL)"],
                 keep="none",                  # 'every' | 'decimate' (every=n) | 'none'
                 windows=[(30e-3, 40e-3)],     # clipped exactly
                 period=20e-3, offset=0.0)     # complete periods only
res = p.simulate(b, t_end=40e-3, recorders=[rec])
r = res.recorded["bus"]
r.windows["v(dp) - v(dn)"]["avg"]   # also integral, rms, min, t_min, max, t_max, t0, t1
r.periods["v(dp) - v(dn)"]["rms"]
r.event_t, r.event_left[...], r.event_right[...]   # both limits at each event
r.event_resolution, r.event_t_right                # 'exact' | 'settled' | 'within_dt'
r.feeding, res.recorder_feed                       # 'in-loop' | 'stored-arrays'
```

- A window that starts exactly on an event starts from the right limit,
  one that ends on an event ends on the left limit, and min / max see
  both limits of events inside it.
- An impulse (an ideal switch closing a capacitor onto a source, a
  restart's jump) is a Dirac: `integral` is the regular part on every
  engine, and the jump is reported by `res.reinit_records` (charge or
  flux `lambda_`, energy `dW`), counted in a window that contains its
  instant or starts at it. `res.avg` / `res.integral` / `time_average(res,
  "i(X)")` and `device_loss_summary`'s `i_avg` do add a capacitor loop's
  charge through device `X` where the record carries it
  (`ReinitRecord.charges`, `pwl`); a recorder's window keeps the regular
  part, so it reads less by that charge (a window that spans a
  `resume_from` could not take the first run's records).
- Event rows say how the right value was obtained (`event_resolution`):
  `'exact'` — the exact engine's right limit at the instant; `'settled'`
  — trbdf2's settled post-event state at the instant (the next line starts
  from it); `'within_dt'` — a bracket: the left limit at `event_t`, the
  end of the first step under the new mode at `event_t_right` (pwl always,
  trbdf2 where its settle did not report). No right limit is invented.
- RMS integrates the line between samples exactly, `h(a² + ab + b²)/3`;
  a product probe is linear between its own samples, as
  `time_average` of the product trace is. EXCEPT in the exact engine's
  loop: there each step's integral and RMS are the closed form of its mode
  (exact for the trajectory, the same at any `dt` / `output_rtol`; a probe
  that is a polynomial of degree ≤ 2 in its readings; sine, pulse, PWM and
  table sources included: they are states of the mode). A piece with no
  closed form (another probe, a user `b_extra_fn`) is the line and warns;
  `res.recorder_feed["closed_form"]` counts both. min / max are the values
  at the samples and window edges.
- `res.avg` / `res.rms` / `res.integral` and the stored-array pass are the
  line between STORED samples: exact for the fixed engine's rule, O(h²)
  otherwise — `engine='exact'` without `dt` stores one sample per 10 µs
  (1e-4 off on a buck's window average). Use an in-loop recorder there.
- **Feeding mode per engine** (`r.feeding`, `res.recorder_feed`):

  | engine | mode | |
  |---|---|---|
  | `pwl`, `trbdf2` | `'in-loop'` | fed from the engine's step hooks while it runs: every accepted step, whatever `store_every` keeps |
  | `exact` (event-driven integrator: diodes, loss ports, controllers, `integrator='rk45'`) | `'in-loop'` | fed from its step hooks: full MNA states, event rows at their exact instants (resolution `'exact'`); not with the junction temperature loop or a fresh `t_start` run |
  | `exact` (`integrator='auto'` / `'bdf2'`) | `'stored-arrays'` | a pass over the stored result (its stored right limits are exact) |

  In-loop readings are functions of the state alone: `v()`, `i()` of an
  inductor / voltage source / branch-form switch or diode / resistor, and
  `p()` of those; any other reading, and runs that bypass the kernel
  Simulation object, use the stored-array pass (`res.recorder_feed["why"]`).
  `store_every > 1` works with in-loop recorders (statistics equal the
  full run's) and is refused by name otherwise; `resume_from` continues the
  record from the snapshot's recorder state.
  `keep="decimate"` keeps fewer rows with statistics from every step.
- **The restart rule (`engine='pwl'`, `discontinuity_restart=True`): the
  in-loop record is the method's own.** A restart step is an SDIRK step
  (stage 1 backward Euler over `γh`, `γ = 1 − 1/√2`). The in-loop feed gives
  the integral-type fields (`integral`, `avg`, `rms`) that step's integral
  as the method takes it — `h[(1−γ)·y(X₁) + γ·y(X₂)]`, the held
  other-mode stage on a mixed step — so `∫i_C dt = C·Δv` and the energy
  ledgers close to round-off; it gives the sample-type outputs (`min`,
  `max`, their times, kept rows, requested times, event rows) only states
  of the trajectory: step ends and the limits at events. The stored-array
  pass sees states only and takes the trapezoid of them. So the two feeds
  agree as follows: kept rows, `min` / `max`, event rows (times and both
  limits) are bit-identical; `integral` / `avg` / `rms` are identical on
  windows without a restart step, and on a restart piece of length `h` on a
  smooth stretch they differ by `|γ − 1/4|·h³·|y″| + O(h⁴)` (0.043·h³·|y″|;
  the trapezoid's own error is h³·|y″|/12, the stage quadrature's
  `|1/3 − γ|·h³·|y″|` = 0.040·h³·|y″|); on a mixed-mode step (stage 1 under
  the other mode) by up to `h·(2(1−γ) − 1/2)·2·max|y|`. Neither is closer to
  the closed form in general: the state errors dominate both (a gated RL:
  1.36e-9 in-loop vs 0.98e-9 stored at 1 µs; a DCM buck's i(L) window:
  −1.98e-4 vs +2.9e-5, the held other-mode stages; see
  [Known limitations](known-limitations.md)). Rule off, and on trbdf2, the
  two feeds are one function.
- `steady_state_stats(result, "name")` looks the name up as a node
  (`result.v`) and as a branch (`result.i`); a name that is both raises
  and asks for `kind='v'` / `kind='i'`. An array must be sampled on
  `result.times`; for a signal with its own time base (observer logs,
  `result.signal(...)`), call `time_average(t_sig, y_sig, ...)`.

Choose a window that spans a whole number of switching (or line)
periods; a fractional period biases the mean by up to half the ripple.

`min` / `max` need no weighting, but on a variable grid they include
every event-landing sample, sub-nanosecond excursions too. With an
explicit `dt` the grid is uniform and `.mean()` agrees with
`time_average` to about four significant digits (the difference is the
half weight the trapezoid gives the two end samples) — the helpers are
still the form that keeps working when the `dt` is dropped.

## Parameter sweeps — `sweep` / `monte_carlo`

```python
out = p.sweep(builder_factory, params={"R": [5, 10, 20]}, kpi_fn=kpi,
              parallel=True, n_workers=4, backend="auto",
              t_end=1e-3, dt=1e-7, switch_fn=pwm)
out.kpis["v_out"]; out.failed; out.backend   # "serial" | "thread" | "process"
```

`backend` applies when `parallel=True`:

- `"auto"` (default) runs the first job in the calling thread and reads
  its `res.step_loop_python_callbacks`. Empty (native schedule) → the
  other jobs run on a thread pool; the kernel releases the GIL, so they
  run in parallel. Any Python callable → a process pool, since
  threads would serialise on the GIL.
- `"thread"` forces threads. `builder_factory` and `kpi_fn` then run
  concurrently in one interpreter: they must not share mutable state.
  Closures work (nothing is pickled).
- `"process"` forces processes (the model before 2.1): every argument
  must pickle, which the native schedules from `make_pwm_switch_fn` and
  friends do not.

Results are in job order and equal the serial run on every backend. A
job that raises is recorded in `out.failed` as `(index, message)` on the
serial and thread backends; the process backend raises. A run without a
`switch_fn` still installs a Python default mask today, so it reports
`("switch_fn",)` and `"auto"` keeps processes for it.

## YAML loader

```python
loaded = p.load_yaml_file("examples/buck.yaml")
# or
loaded = p.load_yaml_string("""
circuit:
  devices:
    - {type: voltage_source, name: V1, from: in,  to: gnd, V: 5.0}
    - {type: resistor,       name: R1, from: in,  to: out, R: 1000.0}
    - {type: capacitor,      name: C1, from: out, to: gnd, C: 1.0e-6}
simulation:
  t_end: 5.0e-3
  dt: 1.0e-6
""")
loaded.builder              # CircuitBuilder
loaded.options              # SimulationOptions (t_start, t_end, dt, ...)
loaded.source               # the path, or '<string>'
loaded.has_simulation       # True: the YAML has a top-level simulation:
loaded.t_start, loaded.t_end, loaded.dt     # read-only, from options
loaded.node_names           # ['in', 'out'] (ground not listed)
loaded.switch_names         # switching branches in SwitchStateMask bit order
loaded.warnings             # non-fatal loader findings (also UserWarnings)

res = p.simulate(loaded)    # t_end / dt from the file; keywords override
```

`simulate(loaded)` takes `t_end`, `dt` (when the file sets one),
`t_start` and `store_every` from the `simulation:` block, and every
other key the file sets (`loaded.simulation_keys`: Newton tolerances and
caps, `integrator`, `rtol`, `atol`, `dt_init`) as the keyword of the same
name; a keyword you pass, then `solver=`, wins. A key the engine the run
lands on cannot honour is not used and raises one `RuntimeWarning`. A
`LoadedCircuit` with no top-level `simulation:` block (or no `t_end` in
it) is refused with a `ValueError` naming the file, unless you pass
`t_end=`.

Controlled and waveform-current-source types: `vccs` (`in_pos`,
`in_neg`, `from`, `to`, `gm`), `ccvs` (`control`, `out_pos`, `out_neg`,
`rm`), `cccs` (`control`, `from`, `to`, `gain`), `gyrator` (`p1_pos`,
`p1_neg`, `p2_pos`, `p2_neg`, `g`), `sine_current_source` (`from`, `to`,
`i_dc`, `i_amplitude`, `frequency`, `phase`), `pulse_current_source`
(`from`, `to`, `i_initial`, `i_pulsed`, `t_start`, `pulse_width`,
`period`, `rise_time`, `fall_time`), `pwl_current_source` (`from`, `to`,
`t` and `i` lists, or `file:` a two-column comma- or space-separated
table relative to the working directory, `#` comments allowed;
`periodic`). These types are strict: an unknown key is an error naming
the device. The older types ignore an unknown key with a `UserWarning`
naming the device and the key.

Device keys. The kinds of the [Device reference](device-reference.md)
also load as a registry entry: `type:` the section's kind, `name:`,
`pins:` the terminals in the builder's order, and each parameter under
its **Name** column (bounds checked as listed there), e.g.
`{type: shockley_diode, name: X, pins: [a, gnd], I_S: 3.0e-12, n: 1.2}`.
That page is the YAML key reference: it is generated from the device
field tables, so a key cannot drift from the loader.

The YAML describes the circuit and run settings only — build any gate
drive yourself (e.g. `make_pwm_switch_fn`) and pass it as `switch_fn=`.

Key checks. The loader accepts only `circuit:` and `simulation:` at the
top level and only `nodes:` / `devices:` / `parameters:` / `subsystems:` /
`probes:` under `circuit:` (`probes:` is a list of probe names, each
resolved against the devices and refused when unknown: [Probes](probes.md));
anything else is ignored with a `UserWarning` naming the key (also listed in
`loaded.warnings`). A `simulation:` block indented
under `circuit:` is refused with the fix spelled out (until 2.0.x it was
ignored and the file loaded with `t_end = dt = 0`). A
`schema: pulsim-v1` netlist is refused as such. Unknown keys inside
`simulation:` (e.g. the v1 spelling `tstop`) are not fatal: each is a
`UserWarning` and an entry of `loaded.warnings`.

## Parts library — `pulsim.lib`

```python
q = p.lib.igbt("AK40N120", paths=["./parts"])   # or PULSIM_PARTS_PATH
spec  = q.switch_spec(Tj=125.0)                   # E_on_table / E_off_table + Tj
cond  = q.conduction_spec(Tj=125.0)               # V_CE_sat / R_CE_sat fitted from the on-state table
chain = q.thermal().foster_stages()               # for add_foster_network
part  = p.lib.import_plecs_xml("~/Downloads/IKW40N120T2.xml")
p.lib.save_part(part, "parts/IKW40N120T2.yaml")
```

* Every part file carries a `provenance:` block (`source`, `source_ref`,
  `retrieved`, `method` ∈ transcribed | imported_plecs_xml | measured |
  vendor_model | synthetic); a file without one is refused by name.
* The parts shipped with Pulsim are **synthetic illustrations** (their
  switching-energy tables are straight lines through the origin). They
  are listed by `list_parts()` but `part()` refuses to resolve them by
  number unless `allow_synthetic=True`.
* Search path: directories passed as `paths=`, then `PULSIM_PARTS_PATH`,
  then the shipped data. The working directory is not searched; a user
  file shadowing a shipped one is announced once.
* A table taken at ONE junction temperature refuses `switch_spec(Tj=)`
  at another temperature unless `allow_tj_mismatch=True` (audit C.1's
  −35 % error). A diode's recovery table becomes `E_rr_curve` +
  `V_R_ref` at the stated `V_ref` and `Tj`.
* `import_plecs_xml` honours the PLECS sign conventions: a `Diode`
  file's switching losses sit in the −V/+I quadrant, a `… with Diode`
  file's diode in the +V/−I quadrant (split out as `Erec`, `v_on_diode`,
  `diode_spec()`). Formulas, class/type mismatches, package
  descriptions, gate-dependent conduction (without `conduction_index`)
  and thermal elements that do not match their branch are refused by
  name; `Variables` Min/Max become `Part.limits`.

## Resuming a run — `SolverSnapshot` / `simulate(resume_from=...)`

```python
first  = p.simulate(b, t_end=1e-3, dt=2e-7)          # engine='pwl'
second = p.simulate(b, t_end=5e-3, dt=2e-7, resume_from=first.final_snapshot)
```

`result.final_snapshot` carries the whole state at the end of a run:
the MNA vector `x`, every device state in one flat vector `dev_state`,
its layout `dev_layout` (instance count per block; the block names are
`SolverSnapshot.dev_layout_names`: `linear_companion`,
`saturable_inductor`, `nonlinear_capacitor`, `lauritzen_diode`,
`igbt_tail`, `pmsm_mna`) and `layout_signature`, and the solver-owned
mode bits `mask` (which switched diodes conduct). A fixed-step snapshot
also carries its time grid (`grid_origin`, `grid_step`, `grid_dt`).
Snapshots pickle (version 5); version-3 and version-4 pickles and those written by
Pulsim 2.0 still load and resume (on a restarted grid, see below).

The 2.0 fields remain as views of the blocks (deprecated, removed in
4.0; pulsim's own code reads `dev_state` only, so the coming warning
fires from user code alone): `history`
(2 reals per linear L / C), `saturable_history` (7 per saturable,
gapped-core or hysteretic-core inductor and per saturable-transformer
magnetising branch: λ, i, v, then the Jiles-Atherton H, M, branch
direction and sub-step count), `coss_history` (3), `lauritzen_history`
(2), `igbt_tail_history` (2), `pmsm_history` (9 per machine), and
`diode_on` (= `mask`). Writing a view turns the snapshot into a
2.0-style payload that a resume converts field by field.

* `engine='pwl'`: a two-segment run with the same `dt` is the continuous
  run bit for bit (states, times and final device state), split between
  gate edges or exactly on one: the resumed run continues the snapshot's
  time grid. A snapshot without a grid (version 3, 2.0, hand-built, or
  TR-BDF2's) restarts the grid at its `t`, and an edge can then land one
  rounding apart (within 1e-11 of each state's scale, measured 8e-12).
* `engine='trbdf2'` / `'auto'` fills a snapshot and resumes from one to
  the run's own tolerance — the step controller's state (last accepted
  `h`, the LTE history) is not carried, so the resumed segment restarts
  from `h_init`. A TR-BDF2 snapshot resumes on the fixed engine (from its
  `x`, device state and mode bits), except one taken where the TR-BDF2
  run ended exactly on a gate edge (`post_edge_derivatives` is True): its
  `x` is the pre-edge solve but its device derivatives are already the
  post-edge ones, and the fixed engine refuses it by name (started from
  that pair it rang and aborted at the next edge). TR-BDF2 resumes from
  it.
* `engine='dsed'` (`'exact'`) writes a snapshot on its event-driven
  integrator (the one diodes, loss ports and controllers use) and on the
  default `'auto'` integrator of a diode-free circuit (its own payload,
  first value 101: a resume continues on `'auto'`, and another integrator
  or control ticks with it are refused by name; `'bdf2'` writes none):
  the reduced state, the mode and the schedule position travel in the
  controller block with kind 3 (no new pickle field), the loss tracker's
  state in field 17, the control ticks' grid in fields 15-16. A resume at
  an instant the uninterrupted run also stops at (a gate edge, a located
  event, a control tick) continues it bit for bit on one machine; a split
  mid-interval takes another step grid until the next gate edge, so the
  two agree to rounding. `t_end` is absolute and `t_start` must be 0 or the
  snapshot's `t`. A pwl / trbdf2 snapshot resumes on it where its full
  state is one state of its stamped mode (the modes are decided at `t` as
  at a start); its snapshot is refused by name on pwl and trbdf2 (no
  companion history to continue from). An in-loop recorder's state
  (field 18) is continued on the event-driven integrator.
* An invalid snapshot, or one whose device layout does not match the
  circuit, is refused by name (the first block that differs) rather
  than resumed from zero. A snapshot without a layout (2.0 pickle,
  hand-built, or a named field written) is checked per history by size. Builder
  initial conditions (`i0=`, `c0=`) are not applied when resuming: the
  snapshot is the state.

`steady_state` refuses a circuit containing any of these devices: its
one-period map is affine only while every dynamic device is a linear
capacitor or inductor. Settle with a transient run and use its
`final_snapshot` instead.

## Periodic steady state — `periodic_steady_state(b, *, period, switch_fn=None, start_from=None)`

Full keyword set and defaults: `max_period_runs=60`, `n_relax=5`, `rtol=None`, `sensitivities=None`, `engine='exact'`, `dt=None`, `options=None`, `closed_loops=None`, `step_observer=None`, `controller_period=None`, `control=None` (see `help(pulsim.periodic_steady_state)`).

Newton shooting on the **true state** `x0` (capacitor voltages and
inductor currents, the dsed reduced state, labels in
`r.state_labels`) at the section `t = 0` — the rising edge of the
zero-phase built-in PWM helpers. Each Newton step is one period of
the dsed exact stepper with every event located in time, and the
Jacobian is the monodromy `M = Φ_K·S_K·…·S_1·Φ_0` (flow Jacobians
`e^{A h}` and saltation matrices), so the commutation pattern may
change between iterations and DCM works. The audit's DCM buck (24 V,
100 µH, 47 µF, 50 Ω, D = 0.3) converges from zero in 5 map
evaluations plus one verification period to `v_C = 8.99624708729 V`
(50-digit reference 8.99624708728943).

```python
sf = p.make_pwm_switch_fn(100e3, 0.3, b.switch_index_of("S"), b.graph.num_switches)
r = p.periodic_steady_state(b, period=1e-5, switch_fn=sf)
r.x0, r.state_labels, r.orbit        # state at t=0; one period (simulate result)
r.multipliers, r.stable              # Floquet multipliers; max|mu| < 1
r.pattern                            # [(event, instant/T)] at the orbit
r.n_period_runs, r.residual_history  # the cost meter, Newton residuals
r.orbit_error_estimate               # max|(I - M)^-1 (P(x0) - x0)|
sm = r.sampled_model(inputs=[("duty", "S")], outputs=["vout"])
sm.response([0.0])                   # H(z=1): d v_out / d D = 23.09 V
```

* **Tolerance.** `rtol` (default 1e-9) bounds the ORBIT ERROR, not
  the residual: Newton stops when every component of `G = P(x0) − x0`
  and of the error estimate `(I − M)⁻¹·G` (the next correction) is
  within `rtol·(scale_i + |x0_i|)`. With a slow multiplier the error
  is `|G|/(1 − |μ|)`: on a DCM boost (|μ| = 0.99894) a residual of
  1.1e-9 V is 1.07e-6 V of state. The estimate includes the map's
  rounding floor `|(I − M)⁻¹|·(u·scale)` (u the double-precision unit
  roundoff): a residual that happens to be exactly 0 does not make
  the orbit exact. When the map's rounding, amplified
  by `1/(1 − |μ|)`, keeps the estimate above `rtol`, the solve raises
  `ConvergenceError` (loosen `rtol`) instead of returning an orbit it
  cannot vouch for.

* **Other engines.** `engine="pwl", dt=T/100` (a gate edge at
  `t = 0`, `T/dt` an integer) or `engine="trbdf2"` (step ceiling `dt`,
  default `T/100`) shoot with that engine's own period runs — the fixed
  engine with its restart rule — and `M` by finite differences with
  Broyden updates: the orbit is the one that engine's transient
  reaches (DCM buck: 12 period runs on `pwl`, 1.2e-11 of the state
  scale from a 4000-period transient). `r.full_state` resumes a
  transient; `sensitivities=` and nonlinear devices are refused.
  `run_periodic_shooting` / `run_harmonic_balance` are deprecated
  delegates of it.

* **Relaxed closure on `trbdf2`.** Only when `rtol` is not passed:
  if the error estimate stalls three times above 1e-9 on the period
  map's event-location noise and fits within 100× of it, the closure
  is relaxed to 1e-8, then 1e-7. The result records it in
  `r.reached_rtol` (1e-9 when nothing was relaxed) and a
  `RuntimeWarning`, once per call at your line, names both closures.
  An `rtol` you pass (1e-9 included) is never relaxed: it raises
  `ConvergenceError` instead.
* **Gate state.** An open-loop `switch_fn` may hold state it only
  reads (a PWM object with `duty` and `f_sw` attributes, a closure over
  a float). Before the solve the gate is evaluated at 257 points over
  `[0, T]` and along its `next_edge_after` edges, and everything it can
  reach (its attributes and slots, function attributes, closure cells,
  defaults, the globals and module attributes its code names, its
  class's attributes; numbers and arrays by value, lists, dicts and
  objects by identity and contents) is compared before and after. A
  change is refused with `UnsupportedError(feature=
  "hidden_controller_state")` naming the first path that changed, e.g.
  `'switch_fn.n_calls' changed`; so is a reachable value with no visible
  state and no `__eq__` (a `random.Random`, a NumPy `Generator`, an
  iterator), named `uncomparable state at ...`, and a gate the probe
  cannot call. Not measured: state that only moves outside the first
  period (a gate that changes itself at `t > T`), the internals of
  pulsim, NumPy, SciPy, the standard library and installed packages
  (their functions and classes are taken as stateless; the user's
  instances of their Python classes are measured); state that returns to
  its start value after the probe's calls; a value compared through its
  own `__eq__` (one without visible state) changes only as `__eq__`
  sees. pulsim's native schedules (`SwitchSchedule`, `NativePwm2Switch`,
  `NativeMultiMaskPwm`) are taken as stateless; any other native object
  the gate reaches (a `CxxPIController`, a chain) is refused as
  uncomparable. The probe calls the gate, so a refused gate is left with
  its state moved. A controller that should
  move belongs in a compiled control graph (`closed_loops=`,
  `control=`), whose state is part of `x0`.
* **Multipliers.** `stable = max|μ| < 1`. An orbit with a multiplier
  outside the unit circle is returned with `stable=False`, and
  `r.unstable_multipliers` names each one: −1 side `flip
  (period-doubling)`, +1 side `fold`, complex `Neimark-Sacker`. A
  multiplier on the unit circle (a lossless LC loop, a floating
  capacitor) is refused: the orbit is not isolated, and the error
  names the states involved.
* **Resume** with `simulate(..., engine='dsed', initial_state=r.x0)`.
* **Small-signal model.** `sampled_model(inputs, outputs)` returns
  `x[k+1] = A x[k] + B u[k]`, `y = C x + D u` with `A = M` and `B =
  ∂P/∂u` from the same propagators: `("duty", switch)` moves the
  switch's turn-off edges by `T` per unit, `("source", name)` is a DC
  source's value. Outputs are state labels, inductor names or node
  names sampled at `t = 0`. `response(f)` is `H(e^{j2πfT})`, valid
  below `1/(2T)`.
* **Covered** (slice 1): linear R, L, C, controlled switches, PWL
  diodes, DC sources, sine sources whose period divides `period`,
  gate schedules that name their edges (`make_pwm_switch_fn` & co.,
  `NativePwm2Switch`, `NativeMultiMaskPwm`, a callable with
  `next_edge_after`). **Refused by name**: an opaque Python
  `switch_fn`, a schedule or source not periodic in `period`, PWM or
  pulse voltage sources, nonlinear and stateful devices, a grazing
  event, a marginal multiplier, an exhausted budget
  (`max_period_runs=60`, with the residual history, last pattern and
  last multipliers).
* `steady_state(...)` and `frequency_response(...)` **without `dt`**
  run on this solver (`frequency_response` takes `B` as a central
  difference of the true-state map in `u`); with `dt` they keep the
  fixed-engine companion-history solve, which raises "no periodic
  orbit found" in DCM.

## SPICE import — `spice_to_builder(text_or_path, *, strict=False, charge='keep')`

`charge='keep'` (default) maps a VDMOS card's CGS / CGDMAX / CGDMIN / A / CJO / TT / RG to `add_power_mosfet`; `charge='drop'` keeps the ideal-gate Level-1 device of 2.0 and lists those parameters as dropped.

`.MODEL` cards are applied: `D(IS N RS BV IBV)` → `add_shockley_diode`
with RS as a series resistor (BV mapped to the kernel's knee at IBV),
LTspice `D(Ron Roff Vfwd)` → `add_diode(g_on = area/Ron, g_off = area/Roff, V_th = 0, V_f = Vfwd)`, LEVEL-1 `NMOS`
→ `add_mosfet_level1(K = KP·W_eff/(2·L_eff)·M, V_T = VTO, λ = LAMBDA)`
with RD/RS series resistors and an explicit body diode when the card
gives IS/JS, LTspice `VDMOS` → the same with K = KP/2, Rds, and the
body diode from Is/N/Rb/BV. `.SUBCKT` instances are flattened with
scoped names (`XA.X1.R1`, node `xa.x1.mid`); `PARAMS:` defaults and
`k=v` on the X line are evaluated in the caller's scope; local
`.MODEL` cards shadow outer ones; `.GLOBAL` nodes and `0`/`gnd` are not
scoped. Refused by name: a `D`/`M` without a model, an undefined model
(`.INC`/`.LIB` are not followed), a non-LEVEL-1 MOSFET, PMOS/`pchan`,
a bulk away from the source with GAMMA, IKF, PWL reverse breakdown,
`AKO:`. Dropped parameters (TT/CJO, gate capacitances, RG, level-2/3
knobs) are listed in one warning; `strict=True` makes them refusals.

## C++ namespace mapping

| Python | C++ |
|---|---|
| `pulsim.CircuitBuilder` | `pulsim::builder::CircuitBuilder` |
| `pulsim.PwlStateSpaceCache` | `pulsim::pwl::PwlStateSpaceCache` |
| `pulsim.run_transient` | `pulsim::solver::run_transient` |
| `pulsim.make_pwm_switch_fn` | `pulsim::sources::make_pwm_switch_fn` |

C++ code lives header-only under `core/include/pulsim/`. Includes you'll commonly need:

```cpp
#include "pulsim/builder/circuit_builder.hpp"
#include "pulsim/pwl/cache.hpp"
#include "pulsim/solver/run_transient.hpp"
#include "pulsim/sources/pwm_switch_fn.hpp"
#include "pulsim/pwl/nonlinear_refresh_mosfet_level1.hpp"   // for combined refresh
```

## All public names

Every name in `pulsim.__all__` (3.2), with the first line of its docstring (`help(pulsim.<name>)` has the rest). Generated from the package; a dash marks a name with no docstring.

| Name | Kind | Summary |
|---|---|---|
| `AcSweepResult` | class | Outcome of one frequency sweep. |
| `AdaptiveResult` | class | Outcome of an adaptive-step transient simulation. |
| `AdaptiveSolution` | class | Output of `DormandPrince5.solve` / |
| `add_bldc` | function | Add a 3-phase BLDC motor. Same topology as PMSM but the |
| `add_boost` | function | Add a boost power stage. |
| `add_bridge_rectifier` | function | Add a four-diode full-wave bridge rectifier to the builder. |
| `add_buck` | function | Add a synchronous-rectifier-style buck power stage. |
| `add_c_block` | function | Attach a custom-code block to ``builder`` (Python step fn, PWL). |
| `add_cauer_thermal_network` | function | Embed a Cauer RC ladder using direct (R, C) parameters. |
| `add_dc_motor` | function | Add a DC motor to the builder. |
| `add_external_device` | function | Add an external device from a library (``lib=``) or from source |
| `add_flyback` | function | Add a flyback power stage. |
| `add_foster_network` | function | Embed a Foster RC ladder into an existing CircuitBuilder. |
| `add_hysteretic_inductor` | function | Add a Jiles-Atherton hysteretic inductor between two nodes, |
| `add_induction_motor` | function | Add a 3-phase squirrel-cage induction motor. |
| `add_pmsm` | function | Add a 3-phase PMSM. Each phase: R_s + L_s + back-EMF source |
| `add_rc_snubber` | function | Add an R-in-series-with-C snubber across two nodes. |
| `add_shared_heatsink` | function | Embed a COUPLED shared-heatsink thermal network into ``builder``. |
| `add_three_phase_grid` | function | Add a balanced 3-phase sinusoidal voltage source. |
| `add_three_phase_line_impedance` | function | Add per-phase line impedance (R in series with L) between two |
| `add_three_phase_rl_load` | function | Add a 3-phase R-L load (Star or Delta connection). |
| `add_three_phase_vsi` | function | Add the power stage of a 3-phase voltage source inverter: three |
| `ai_guide` | function | Return the Pulsim usage guide for AI coding assistants (and people). |
| `average_power_at_node` | function | Compute average power flowing into / through a node, given |
| `BHLoopResult` | class | Output of `compute_bh_loop`. |
| `bind_pi_to_duty_callable` | function | Like `bind_pi_to_switch` but returns the controller as a |
| `bind_pi_to_switch` | function | Return a `ClosedLoop` that wires a PI controller's output |
| `BLDC` | class | Brushless-DC motor — same structure as PMSM but trapezoidal |
| `BlockSpec` | class | One block in a `MixedDomainBlockChain`. |
| `BoostResult` | class | Output of `add_boost`. |
| `BridgeRectifierResult` | class | Output of `add_bridge_rectifier`. Holds the branch IDs of |
| `BuckResult` | class | Output of `add_buck`. Carries the deterministic device |
| `Cancelled` | exception | Raised by long-running analyses when the user's |
| `catalog` | function | Print the pulsim catalogue, optionally filtered by category. |
| `CauerStage` | class | One stage of a Cauer (physical) thermal ladder. |
| `CBLOCK_ABI` | constant | `str` |
| `CBlockHandle` | class | Live handle for an added C block (returned by `add_c_block`). |
| `CExport` | class | The generated C and its interface. |
| `ChannelTable` | class | Tabulated MOSFET channel I_D(V_GS, V_DS) for add_power_mosfet(channel=): a rectilinear grid, V_DS from 0, … |
| `ChargeLaw` | class | A nonlinear capacitor's charge law: junction C0/(1+v/V0)^m, a ChargeTable, or the SPICE VDMOS gate-drain … |
| `ChargeTable` | class | Monotone charge law Q(v) for a nonlinear capacitor: knots (v, Q, C), cubic Hermite with C as exact … |
| `Circuit` | class | Immutable circuit (add-immutable-circuit-ir). Built with `builder.build()`; a handle to shared, read-only … |
| `CircuitBuilder` | class | High-level v2 circuit constructor. Hides the two-object Graph + DevicePool setup; users pass string node … |
| `ClarkeTransform` | class | abc → αβ0 (amplitude-invariant convention: a balanced set of peak V gives \|αβ\| = V). |
| `ClosedLoop` | class | Output of `bind_pi_to_switch` — packages the per-loop |
| `CommutationEvent` | class | Sub-step commutation timing event (V2.2 + V3). |
| `Comparator` | class | Schmitt trigger / hysteretic comparator. |
| `compare` | function | Overlay `signal` from multiple `SimulationResult` instances. |
| `compute_bh_loop` | function | Compute the B-H loop from an inductor's current history. |
| `compute_dc_op` | function | Compute the DC operating point of a circuit. |
| `compute_temperature` | function | Convolve P(t) with Z_th(t) to get ΔT_j(t), then add T_amb. |
| `ConductionTable` | class | On-state voltage V_on(i, Tj) [V] on a rectilinear grid, read like pulsim.LossTable (multilinear, … |
| `Continuous` | constant | `Rate` |
| `ControlGraphBuildError` | exception | Inappropriate argument value (of correct type). |
| `convection_coefficient` | function | Approximate convective heat-transfer coefficient h [W/(m²·K)]. |
| `convection_resistance` | function | Sink-to-ambient convective resistance ``R_th = 1 / (h · area)`` [K/W]. |
| `ConvergenceError` | exception | Unspecified run-time error. |
| `core_loss` | function | Convenience: total core loss (W) for either a scalar (B_peak, |
| `core_loss_jiles_atherton` | function | Convenience: pull the inductor current straight from a |
| `core_material` | function | Look up a built-in material by name. Raises KeyError if not found. |
| `CoreLossElements` | class | Result of `fit_core_loss_elements`. |
| `CoreMaterial` | class | One ferrite / powder-core material. |
| `DcMotor` | class | A DC motor instance. Holds parameters + a `Mechanical` block. |
| `Decimate` | class | ``RecordOptions.when``: keep every n-th row; the same as ``simulate(store_every=n)``. |
| `DelayBlock` | class | FIFO-buffer delay: outputs the input from `samples` updates ago. |
| `device_fields` | function | The value fields of device kind ``kind`` (its YAML / ``components()`` |
| `device_loss_summary` | function | Walk every resistor, inductor, ideal-switch and switched-diode |
| `device_thermal_summary` | function | End-to-end ``per-device P(t) → T_j(t)`` glue. |
| `DevicePath` | class | Which code stamps the Newton kinds (add-unified-device-interface): Legacy = the hand stamps (default), … |
| `DevicePool` | class | Pulsim device parameter pool. Build via CircuitBuilder; access via builder.pool. |
| `Differentiator` | class | Filtered backward-difference derivative. |
| `DormandPrince5` | class | Embedded-pair Dormand-Prince 5(4) adaptive ODE integrator. |
| `double_pulse_metrics` | function | The module docstring's measurements on any waveform set (Pulsim's or |
| `double_pulse_test` | function | Run the clamped inductive double-pulse test on ``device``. |
| `DoublePulseResult` | class | — |
| `DutyRegister` | class | A duty a controller writes (`write(value, t)`) and a make_carrier_pwm_fn modulator reads. … |
| `EfficiencyCalculator` | class | Static helpers to express converter efficiency η in the three |
| `electrothermal_steady_state` | function | Self-consistent steady-state T_j with temperature-dependent loss. |
| `engine_capabilities` | function | The kernel's device-kind capability table: {kind: {'class': solve class, … |
| `EventRows` | class | Both limits of the whole state at every event a run reported |
| `exact_route` | function | Classify every segment of the run ``simulate(builder, t_end, engine='exact', ...)`` as |
| `example` | function | Print a runnable code snippet for `name`. |
| `export_c` | function | Render ``chain`` (built against ``builder``) to C. |
| `extract_phasor` | function | Single-frequency DFT — returns the complex Fourier |
| `fast_block` | function | Decorator: turn a Python control function into a Numba-JIT |
| `FastBlock` | class | A JIT-compiled callable returned by `fast_block`. |
| `FirstOrderLowPass` | class | y_k = y_{k-1} + (dt / τ) · (x_k − y_{k-1}). |
| `fit_core_loss_elements` | function | Fit the in-loop loss elements of a core segment to sine loss data. |
| `fit_foster_from_zth` | function | Fit a Foster network to a measured / datasheet Z_th(t) curve. |
| `fit_ja_from_bh_curve` | function | Least-squares fit of the five Jiles-Atherton parameters to a |
| `FluxMapDQ` | class | Saturating, cross-coupled PMSM dq flux map as the gradient of ONE co-energy W'(i_d, i_q), a C2 bicubic … |
| `FluxMRASObserver` | class | Model-Reference Adaptive System (MRAS) speed observer for the |
| `FlybackResult` | class | Output of `add_flyback`. Holds the primary + secondary |
| `FosterStage` | class | One Foster pole: a parallel R_th // C_th block. |
| `Gain` | class | y = k · x. Stateless. |
| `gain_margin_from_loop` | function | Gain margin in dB from loop gain L(jω). |
| `get_include` | function | Directory to pass as ``-I`` when compiling an external device model. |
| `Graph` | class | Pulsim topology graph. Build via CircuitBuilder; access via builder.graph. |
| `GridKind` | class | What grid a result's rows sit on (add-probes-and-recorders D3). |
| `GridWarning` | warning | An unweighted sample statistic over a non-uniform time grid. |
| `HeatsinkDevice` | class | One device mounted on a shared heatsink. |
| `HystereticInductor` | class | A hysteretic-core inductor: Jiles-Atherton INSIDE the Newton |
| `IdealDiodeParams` | class | Parameters for the smooth-blend nonlinear IdealDiode model (Layer 4 V3). Used by … |
| `igse_loss_density` | function | Improved Generalized Steinmetz Equation (iGSE) on an arbitrary |
| `im_parameters_from_nameplate` | function | Convert datasheet info to an `InductionMotor` parameter |
| `InductionMotor` | class | Three-phase squirrel-cage induction motor — dq stationary-frame |
| `instantaneous_power_3phase` | function | Instantaneous three-phase active power: P(t) = Σ v·i. |
| `Integrator` | class | y_k = clamp(y_{k-1} + gain · dt · x_k, output_min, output_max). |
| `InternalError` | exception | Unspecified run-time error. |
| `InverseClarkeTransform` | class | αβ0 → abc (inverse of `ClarkeTransform`). |
| `InverseParkTransform` | class | dq → αβ with rotor angle θ (inverse of `ParkTransform`). |
| `JilesAthertonModel` | class | Stateful J-A integrator. Feed ``update(H_new, dt)`` once per |
| `JilesAthertonParams` | class | Five Jiles-Atherton parameters. |
| `KpiCheckResult` | class | Outcome of one metric check. |
| `KpiGate` | class | Define spec gates over a set of named metrics. |
| `KpiReport` | class | Aggregate result over all metrics in a KpiGate.check() call. |
| `KpiValue` | class | A KPI and its gradient. Unpacks as ``value, grad``; ``grad`` is |
| `Limiter` | class | Hard clamp: y = clamp(x, min, max). Stateless. |
| `list_core_materials` | function | Names of all built-in materials. |
| `list_reference_materials` | function | Names of materials with pre-fitted Jiles-Atherton parameter |
| `list_topologies` | function | Print the ready-to-run examples in `examples/scripts/`. |
| `LiveScope` | class | Live-updating oscilloscope GUI for a running v2 simulation. |
| `LiveStream` | class | Thread-safe streaming output for a running simulation. |
| `load_baseline` | function | Load a baseline KPI dict from a JSON file. |
| `load_yaml_file` | function | Parse a YAML circuit description from disk. Returns LoadedCircuit(builder, options); errors and warnings … |
| `load_yaml_string` | function | Parse a YAML circuit description from an in-memory string. Returns LoadedCircuit(builder, options). Warns … |
| `LoadedCircuit` | class | Result of `load_yaml_*`: a populated `CircuitBuilder` (`.builder`) + the `simulation:` block (`.options`). |
| `LookupTable1D` | class | Sorted x-array → linearly interpolated y. Used for |
| `loop_gain` | function | Compute L(jω) = C(jω) · G(jω) where C is a PI controller. |
| `LossAccumulator` | class | Accumulates conduction + switching loss over a simulation run. |
| `LossTable` | class | Switching energy on a rectilinear ``(v, i, Tj)`` grid. |
| `LossTable3D` | class | Switching energy E(v, i, Tj) [J] on a rectilinear grid, read like pulsim.LossTable: multilinear, linear … |
| `make_bidirectional_observer` | function | Close the second half of the loop: temperature -> the matrix. |
| `make_bldc_observer` | function | Build a `MotorObserverBundle` for a BLDC with trapezoidal |
| `make_carrier_pwm_fn` | function | A SwitchSchedule: a sawtooth carrier of `period` (starting at `phase` seconds) compared with the … |
| `make_combined_switch_fn` | function | Compose multiple switch_fn callbacks into a single SwitchSchedule whose mask is the bitwise OR of all … |
| `make_constant_switch_fn` | function | A SwitchSchedule that returns `mask` at every time (no edges). Evaluated in C++: simulate() uses it for … |
| `make_dc_motor_observer` | function | Build a `MotorObserverBundle` for a DC motor. |
| `make_dead_time_pwm_pair_fn` | function | Build a SwitchSchedule driving a complementary HS/LS half-bridge pair at `frequency` with `duty` and … |
| `make_edge_list_fn` | function | A SwitchSchedule from explicit gate edges (t, switch_idx, on): the bit takes `on` at t and holds it until … |
| `make_electrothermal_heatsink_observer` | function | Closed-loop electro-thermal observer for the transient path. |
| `make_fuse_switch_fn` | function | Return a ``(switch_fn, step_observer)`` pair for a thermal fuse. |
| `make_heatsink_observer` | function | ``(step_observer, b_extra_fn)`` injecting each device's power into |
| `make_hysteretic_inductor_observer` | function | REMOVED — the hysteretic inductor is solved inside the Newton |
| `make_induction_motor_observer` | function | Build a (step_observer, b_extra_fn) pair for an induction motor. |
| `make_phase_control_fn` | function | Firing schedule of a p-pulse line-commutated converter (p = len(switch_indices)): gate k is ON for `width` … |
| `make_phase_shift_full_bridge_fn` | function | Build a SwitchSchedule driving a phase-shift full-bridge: two HS/LS half-bridge legs at 50 %% duty each, … |
| `make_pmsm_observer` | function | Build a `MotorObserverBundle` for a PMSM with sinusoidal |
| `make_pwm_switch_fn` | function | Build a SwitchSchedule that toggles `switch_idx` ON during the first `duty · T` fraction of each period (T … |
| `make_spwm_pair_fn` | function | Build a SwitchSchedule driving a HS/LS half-bridge with naturally-sampled SPWM: instantaneous duty = 0.5 + … |
| `make_thermal_observer` | function | Return a ``(step_observer, b_extra_fn)`` pair that drives the |
| `make_three_phase_spwm_fn` | function | Build a SwitchSchedule driving a 3-phase 2-level VSI with SPWM: common carrier, sine modulation references … |
| `make_thyristor_switch_fn` | function | Return a ``(switch_fn, step_observer)`` pair that models a |
| `MathBlock` | class | Generic 1- or 2-input math op selected by string. |
| `Mechanical` | class | Rotational mechanical model: J · dω/dt = T_em − T_load − B · ω. |
| `MixedDomainBlockChain` | class | Topologically-evaluated list of mixed-domain blocks. |
| `MnaSweepResult` | class | Outcome of an impulse-FFT frequency sweep. |
| `monte_carlo` | function | Run a Monte Carlo simulation over random parameter draws. |
| `monte_carlo_path_aware` | function | Path-aware Monte Carlo (v1.4.0). |
| `MotorObserverBundle` | class | Bundles a motor's ``(step_observer, b_extra_fn)`` pair together |
| `MovingAverageFilter` | class | First-order exponential moving average — `y_k = α·y_{k-1} + (1-α)·x_k`. |
| `NameNotFoundError` | exception | Raised by `SimulationResult.v` / `.i` / `.power` and the |
| `NativeLiveStream` | class | Live data stream backed by a C++ lock-free ring buffer. |
| `NativeMultiMaskPwm` | class | Native multi-mask PWM (K-mask schedule cycling through phase boundaries). For 3-level inverters (P→O→N … |
| `NativePwm2Switch` | class | Native 2-switch complementary PWM for DSED. Pass directly as `switch_fn=` to … |
| `NetlistError` | exception | Inappropriate argument value (of correct type). |
| `NewtonRoundoffBudgetExceeded` | exception | Unspecified run-time error. |
| `NominalWarning` | warning | Every warning about declared nominal values (a `UserWarning`): a nominal capped, or dropped by a raw kernel entry. |
| `OpAmp` | class | Saturating ideal op-amp — y = clamp(gain · (in_pos − in_neg), rails). |
| `option_capabilities` | function | The option x engine table: ``{keyword: {engine: honoured}}``. |
| `OptionsError` | exception | Inappropriate argument value (of correct type). |
| `Parameter` | class | A named parameter (`builder.param(name, value, unit)`). Pass it to any `add_*` in place of a number: the … |
| `ParkTransform` | class | αβ → dq with rotor angle θ. |
| `parse_block_chain` | function | Build a chain from a parsed YAML dict. |
| `parse_spice_netlist` | function | Parse a SPICE netlist string into a list of `SpiceElement`s |
| `parse_spice_value` | function | Parse a SPICE value (with engineering suffix) into a float. |
| `Period` | class | ``Recorder(keep='times', times=Period(T, offset))``: one row every |
| `periodic_steady_state_supported` | function | ``(True, "")`` when `periodic_steady_state` can solve this |
| `PeriodicShootingResult` | class | Output of `run_periodic_shooting`. |
| `phase_margin_from_loop` | function | Phase margin in degrees from loop gain L(jω). |
| `PIController` | class | Discrete-time proportional + integral controller. |
| `PIDController` | class | Discrete-time PI + filtered D. |
| `PLL` | class | Single-phase / αβ-frame PLL. |
| `plot_bode` | function | Render a Bode plot. `compare_analytical(freqs) → complex` |
| `plot_currents` | function | Plot inductor or source branch currents. |
| `plot_nyquist` | function | Render a Nyquist plot from any object with ``H`` (complex |
| `PMSM` | class | 3-phase permanent-magnet synchronous motor. |
| `predict_overshoot` | function | Predict the LC-tank overshoot voltage: |
| `predict_zth_curve` | function | Predict ``Z_th(t)`` from a list of FosterStage. |
| `PreflightFinding` | class | One topology issue the preflight pass found, and what it did about it. |
| `PreflightIssue` | class | — |
| `PreflightOptions` | class | Knobs for the preflight pass. |
| `PreflightReport` | class | What the topology preflight found, and which reference ties it inserted. Empty when the circuit was … |
| `Probes` | class | ``RecordOptions.what``: keep only these probe columns (probe names, as |
| `PseudoTransientConfig` | class | Knobs for the ``"settle"`` strategy — running a transient until |
| `PulsimError` | exception | Common base class for all non-exit exceptions. |
| `PwlStateSpaceCache` | class | PWL state-space cache. Pre-factors the MNA matrix for every reachable switch combination + dt. |
| `PwmGenerator` | class | Naturally-sampled PWM modulator — outputs 0/1 based on whether |
| `PythonBlock` | class | A control-graph block that runs Python: ``fn(**inputs)`` (or |
| `RadauIIA3` | class | Implicit Radau IIA(3) — 2-stage, order 3, L-stable. |
| `Rate` | class | Sample rate of a group of control-graph blocks. |
| `RateLimiter` | class | Limit how fast a signal can change. |
| `recommend_snubber` | function | Size an RC snubber for a given hard-switched topology. |
| `Recorder` | class | What one recorder evaluates and keeps. |
| `Recording` | class | One recorder's output: named arrays. |
| `RecordOptions` | class | What the run's result table holds (add-probes-and-recorders 7.5), |
| `reference_material` | function | Look up a pre-tuned J-A parameter set by material name. |
| `ResolutionWarning` | warning | A fixed-step (`pwl`) run whose `dt` does not resolve the circuit: |
| `RetiredDeviceError` | exception | Raised by a builder method whose device was retired because it |
| `run_ac_sweep` | function | Sweep frequency and build an AC frequency response. |
| `run_mna_sweep` | function | Fast frequency sweep via impulse response + FFT. |
| `run_periodic_shooting` | function | Deprecated: use ``periodic_steady_state(builder, period=T, |
| `run_transient` | function | Run a fixed-dt transient simulation. switch_fn(t) → SwitchStateMask; b_extra_fn(t) → Vector adds to … |
| `run_transient_adaptive` | function | Adaptive-step transient driver. |
| `runaway_margin` | function | Is the loss-temperature loop stable? |
| `RunOptions` | class | Run options of sim::Simulation: one field per simulate() keyword the kernel reads. None = not set (the … |
| `RunStats` | class | Engine-independent run counters; zero where an engine does not report one. `engine` names the engine that … |
| `SampleHold` | class | Zero-order hold sampled at a fixed period. |
| `save_baseline` | function | Save a KPI dict to a JSON baseline file. |
| `save_freq_response` | function | Save a frequency-response result (AcSweepResult / MnaSweepResult) |
| `schematic` | module | Schematic rendering and auto-layout for Pulsim circuits. |
| `scope` | function | One-line waveform plot. |
| `scope_fft` | function | FFT of a node signal — magnitude vs frequency. |
| `scope_grid` | function | Multi-panel waveform plot with per-panel configuration. |
| `SensitivityResult` | class | ``dx/dp`` along an exact-path run. |
| `sequence_components` | function | Symmetrical-components decomposition (Fortescue) at a single |
| `SettleConfig` | class | Knobs for the ``"settle"`` strategy — running a transient until |
| `shared_heatsink_steady_state` | function | Steady-state junction temperatures for N devices on ONE heatsink. |
| `SharedHeatsink` | class | Handle returned by `add_shared_heatsink`. |
| `shockley_saturation_current_at` | function | Saturation current at temperature `T_kelvin`, given its value at `T_ref_kelvin` — SPICE's law. This is the … |
| `shockley_voltage_for_current` | function | Closed-form inverse of the Shockley law: the forward voltage that carries `i` amps. Useful for sizing and … |
| `Signal` | class | A trace on a non-uniform grid: ``ndarray`` with ``t``, ``avg()``, |
| `SignalDemux` | class | Broadcasts one input to N outputs. |
| `SignalMux` | class | Selects one of N inputs based on `selector` (integer index). |
| `simulate` | function | Build the cache and run a transient simulation. |
| `Simulation` | class | ``Simulation(circuit, options)``: one simulation, planned by the kernel. |
| `SimulationAborted` | exception | Unspecified run-time error. |
| `SimulationOptions` | class | Inputs to run_transient: time window + dt + Newton / event-iteration knobs. |
| `SimulationResult` | class | Output of run_transient: parallel `times` and `states` arrays, plus event diagnostics. |
| `SingularError` | exception | Unspecified run-time error. |
| `SlidingModeObserver` | class | Sliding-mode rotor observer for a PMSM. |
| `SnubberRecommendation` | class | Sized RC snubber + predicted operating-point metrics. |
| `SolverOptions` | class | Advanced kernel options for `simulate`. |
| `SourceStepConfig` | class | Knobs for the `source_step` strategy. |
| `SourceTermWarning` | warning | A ``b_extra_fn`` declared ``interpolate_between_steps = True`` that a |
| `SpaceVectorModulator` | class | Space-vector PWM (SVM) for a 3-leg VSI. |
| `spice_to_builder` | function | Parse a SPICE netlist string OR file path and return a |
| `SpiceElement` | class | One parsed SPICE element. `kind` is the first letter (R, C, |
| `stability_margins` | function | Compute gain margin (GM, dB) and phase margin (PM, °) from a |
| `StateMachine` | class | Mealy state machine — mode ∈ {"toggle", "level", "sr_latch"}. |
| `steady_state_stats` | function | Time-weighted mean / RMS / min / max / ripple of a result trace. |
| `steinmetz_loss_density` | function | Classic Steinmetz: P_v [W/m³] = K · f^α · B_peak^β. |
| `Subtract` | class | y = a − b. Stateless. |
| `suggest_nominals` | function | ``{"v(node)" \| "i(device)": (value, reason)}`` for ``builder``'s |
| `Sum` | class | N-input weighted sum: y = Σ w_i · x_i. |
| `sweep` | function | Iterate `simulate()` over a parameter grid. |
| `sweep_path_aware` | function | Path-aware grid sweep over named component parameters (v1.4.0). |
| `SweepResult` | class | Result of a parameter sweep or Monte Carlo run. |
| `SwitchMaskRecorder` | class | Wrap a ``switch_fn`` to record the *actual* mask it returns at |
| `SwitchSchedule` | class | A switch_fn that knows its own gate edges: returned by make_pwm_switch_fn, make_dead_time_pwm_pair_fn, … |
| `SwitchStateMask` | class | Bit-vector identifying the on/off state of every switching branch. Construct with the total number of … |
| `TempCoLoss` | class | A device's dissipation as a function of junction temperature. |
| `TempCoResistance` | class | A resistance in the circuit that follows a junction temperature. |
| `thermal_voltage` | function | Thermal voltage kT/q [V] at a junction temperature [K]. 25.85 mV at 300 K. NOTE, because it is the … |
| `ThermalLimitMonitor` | class | Halts a simulation when junction temperature exceeds a limit. |
| `ThreePhaseLegIndices` | class | Switch-index assignment for the 6 power devices of a 3-phase 2-level VSI. Caller must add the switches in … |
| `ThreePhaseRLLoadResult` | class | Output of `add_three_phase_rl_load`. |
| `ThreePhaseVsiResult` | class | Output of `add_three_phase_vsi`. |
| `TIM_CATALOG` | constant | `dict` |
| `tim_resistance` | function | Conductive resistance of a thermal-interface layer [K/W]. |
| `time_average` | function | Time-weighted average of ``y(t)`` over ``[t_from, t_to]``. |
| `time_rms` | function | Time-weighted RMS of ``y(t)`` over ``[t_from, t_to]``. |
| `time_window` | function | Return the samples of ``y(t)`` inside ``[t_from, t_to]``. |
| `TimeStats` | class | Time-weighted statistics of one waveform over one window. |
| `tour` | function | Print a one-page walking tour of pulsim — read top to bottom. |
| `TransferFunction` | class | Discrete-time transfer function in direct form II. |
| `tune_pi_from_bode` | function | Auto-tune a PI controller from a measured plant Bode. |
| `UnsupportedError` | exception | Inappropriate argument value (of correct type). |
| `value_and_grad` | function | ``f(x) -> (value, gradient)`` for ``scipy.optimize.minimize(..., |
| `voltage_unbalance_factor` | function | IEEE 1159 voltage unbalance factor: |
| `wire_c_blocks_from_yaml` | function | Add one or more C blocks from a YAML / Python ``c_blocks`` spec. |
| `wire_chain_from_yaml` | function | Wire a `CxxBlockChain` from a YAML or Python chain spec. |
| `with_event_limits` | function | The result's trace with BOTH limits of every event (public |
