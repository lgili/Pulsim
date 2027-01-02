Closed forms used below.

- Discrete P loop on an RC (τ = 1 ms) through a zero-order-hold
  controlled source, `T_s = 100 µs`, `K_p = 2`, set-point 1 V, zero
  state: `a = e^{−0.1} = 0.904837418036`,
  `v[k] = (2/3)·(1 − p^k)`, `p = a − 2(1 − a) = 0.714512254108`;
  `v[10] = 0.643545722992`.
- Same loop with `compute_delay = one_sample`:
  `v[k+1] = a·v[k] + (1 − a)·K_p·(1 − v[k−1])`, roots 0.5722416 and
  0.3325958; `v[10] = 0.659695654069`.
- Continuous PI (`K_p = 1`, `K_i = 2000 s⁻¹`) on the same RC, unit
  step: `v(t) = 1 − e^{−1000t}·cos(1000t)`; `v(0.5 ms) = 0.467719269784`,
  `v(1 ms) = 0.801233889654`.
- Hysteresis current control of an RL (10 V, 1 Ω, 1 mH, ideal freewheel
  path, band 5 A ± 0.5 A): rise and fall times `−τ·ln(4.5/5.5) =
  200.6707 µs` each, period 401.3414 µs.

## 1. Characterisation (no behaviour change)
- [x] 1.1 Tests of today's behaviour: a three-block chain inserted in reverse order differs from the same chain inserted in order (records the size of the difference); a channel read before it is written reads 0
- [x] 1.2 Tick-count tests on every engine for one loop (10 kHz, 20 ms: 200 ticks due) and two rates (2 kHz PI + 20 kHz monitor, 20 ms: 40 and 400 due); expected-failure where `fix-control-tick-semantics` has not landed (198 on pwl; 400 PI ticks on trbdf2)
- [x] 1.3 Count Python calls per run for a C++ chain, a `ClosedLoop` and a C block (baseline for the gate in 9.2)

## 2. Index slots and typed inputs
- [x] 2.1 Signals as slots in a flat array; `Input = Signal | Const | Probe | Time`; names kept in the builder only
- [x] 2.2 State arrays `xd`, `xc`; blocks hold slices (state stays in each block's POD, owned by the graph; flat `xd`/`xc` arrays wait for the snapshot work of 6.1 — DECISIONS G5)
- [x] 2.3 Test: results bit-identical to the string-keyed chain on the existing blockchain tests

## 3. Schedule
- [x] 3.1 Direct-feedthrough table per block kind and input
- [x] 3.2 Kahn order with deterministic ties; two-phase execution (outputs, then updates)
- [x] 3.3 Tarjan SCC; build error naming the loop's blocks
- [x] 3.4 Tests: any insertion order of the task 1.1 chain gives bit-identical results; `Gain → Sum → Gain → (back)` raises naming the three blocks, and runs once a `DelayBlock` is inserted; the build lists pairs whose order differs from insertion

## 4. Rates
- [x] 4.1 `Rate` on groups; inheritance for stateless blocks; error for a stateful block with no rate
- [x] 4.2 Integer tick counter; ticks delivered by the Phase 0 scheduling; remove the throttles at `control.py:1350-1355`, `c_block.py:387-390` and in the chain observer
- [x] 4.3 `compute_delay`: zero, a time, one sample
- [x] 4.4 Tests: tick counts of task 1.2 exact on every engine; discrete P loop `v[10] = 0.643545722992` and `v[k] → 2/3` within 1e-9 on the exact strategy and within the engine tolerance elsewhere; with `one_sample`, `v[10] = 0.659695654069`

## 5. Block library
- [x] 5.1 Port `Comparator`, `RateLimiter`, `SampleHold`, `TransferFunction`, `StateMachine`, `OpAmp`, `DelayBlock`, `SignalMux`, `SignalDemux`, `LookupTable1D`
- [x] 5.2 Remove the Python evaluator and the fallback at `blockchain.py:268-281`; unknown block kind is a build error
- [x] 5.3 Tests: each ported block against its Python class on 10⁴ random inputs, bit-identical; `use_kernel=False` raises a deprecation error naming the replacement

## 6. Tick events and outputs (needs `add-unified-event-queue`)
- [x] 6.1 Discrete groups on queue tick events; graph state in the solver snapshot (G32: on pwl with control_tick='state' every rate group is a kernel queue source, byte-identical to the self-ticking state time; label time stays the default and ticks itself; G33: the state pickles. History — G26: the graph state rides in `SolverSnapshot.control_state` and `resume_from` restores it; the tick events wait for the event queue, `next_due()` gives their offset; add-unified-event-queue: the groups tick on queue events on trbdf2 and dsed, and the snapshot carries each tick source's grid origin and next k (event-queue DECISIONS 9, 13); NOT done: on pwl a graph still ticks itself in label time)
- [x] 6.2 `Modulator` sink writing the duty register; `ControlledSource` sink; discrete `Gate` (G23 / G28; add-unified-event-queue DECISIONS 12: `ChainPwmGate` legs are `events::CarrierPwm` on `DutyRegister`s the graph writes after every pass; `drive_source` is the `ControlledSource` sink; `MixedDomainBlockChain.gate` is the discrete `Gate`. The graph's sink uses Immediate latching on one switch per leg; `AtCarrierStart` and a dead-time leg exist in `CarrierPwm` / `make_carrier_pwm_fn`, not yet as graph options)
- [x] 6.3 Tests: realised duty within 1 ppm of the commanded one on the variable-step engines (0.4 ppm measured with scheduled ticks); `n_gate_events` equals the analytic edge count; snapshot and resume in the middle of a period reproduces the uninterrupted run bit for bit (partial, G23: duty within 1 ppm and `n_gate_events` = 2 per period on trbdf2 in `python/tests/test_closed_loop_reference.py`; G26: resume mid-period bit for bit on pwl, refused by name on trbdf2 until the queue ticks at the graph's own grid; G33: pwl label and state resume on and between ticks bit for bit, from memory and from a pickle; trbdf2 pickled = in-memory bit for bit, within 6e-9 of the uninterrupted run; dsed has no snapshot — hook request)

## 7. Continuous rate (needs `add-unified-device-interface`)
- [x] 7.1 Continuous subgraph compiled into one residual contribution (`f_c`, `h`) on the AD scalar (`core/include/pulsim/blockchain/continuous.hpp`, `ContinuousSubgraph::solve_and_stamp` with exact IFT Schur Jacobian via `StatefulHistories`/`device::StepCtx` in `trbdf2`/`pwl`, and `NativeCircuitBuilderAdapter::augment_entry_with_continuous_` into `[x_circuit; x_c]` in `dsed`; snapshot/resume via `SolverSnapshot.continuous_control_state`; refuses discrete-only blocks, Tarjan SCC algebraic loops, `export_c`, and non-PWA continuous blocks on `dsed` by name)
- [x] 7.2 Comparator `Gate` as a state event with hysteresis (`threshold ± hysteresis/2` zero-crossings located in `dsed` via `PEDSimulator` continuous predicates and in `trbdf2` via Illinois bracketing + landing; refused by name on `pwl`)
- [x] 7.3 Piecewise-affine continuous blocks as affine regions (`Limiter`, `OpAmp`, `LookupTable1D`, saturating `PIController`, saturating `Integrator` break points / anti-windup regions located as state events in `dsed` and `trbdf2`; inline piecewise evaluation in `pwl`)
- [x] 7.4 Tests: `core/tests/layer2/test_continuous_control_graph.cpp` (5 test cases, 48 assertions) & `python/tests/test_continuous_control_graph.py` (5 tests) — continuous PI on RC (`tau = 1 ms`): `v(0.5 ms) = 0.467719269784` within `3.29e-13` on `exact` (`dsed`) and `2.44e-9` on `trbdf2` at `rtol=1e-8`, `v(1 ms) = 0.801233889654` within `4.12e-13` on `exact` and `8.92e-9` on `trbdf2`, fixed `pwl` with `discontinuity_restart=True` `err(1e-6)/err(1e-7) = 100.22x`; hysteresis RL (`10 V, 1 Ohm, 1 mH, 5 A ± 0.5 A`): rise/fall `200.6707 us` within `2.03e-12 s` and ripple `1.000 A` within `7.11e-15 A` on `exact` (`dsed`), `< 1e-7 s` / `< 1e-5 A` on `trbdf2`, `pwl` refuses `cmp` by name; saturating continuous PI, `Limiter`, and `LookupTable1D` cross limits/knots as located state events matching between `dsed` and `trbdf2` within `< 1e-6`

## 8. C export
- [x] 8.1 (block_laws.h; DelayBlock and SignalDemux are a FIFO and a copy, DECISIONS G19) One expression per block kind rendered to the kernel and to C
- [x] 8.2 `export_c`: state struct, init, per-rate step functions, rate tables, C-block shim for single-rate graphs
- [x] 8.3 (also a rate with a compute_delay) Refusals: `PythonBlock`, source-less `CBlock`, continuous blocks
- [x] 8.4 (also -Wextra; tick counters tested at 10^9) Tests: for every block kind and for a PI + limiter + PWM graph, the export compiled with `-ffp-contract=off` and loaded through `add_c_block` reproduces the in-kernel graph bit for bit over 10⁴ ticks; the export compiles with `-std=c99 -Wall -Werror -pedantic` and contains no `malloc`

## 9. Consolidation
- [x] 9.1 (label-time groups keep every closed-loop number, DECISIONS G13–G16) `MixedDomainBlockChain`, `bind_pi_to_switch`, `bind_pi_to_duty_callable`, `add_c_block`, YAML chains build a `ControlGraph`; closures through the `PythonBlock` adapter with a deprecation warning; remove the two composition blocks in `simulate()`
- [x] 9.2 (also on the consolidated paths: `bind_pi_to_switch(measured="out")` and a compiled C block make 0 Python calls on pwl and trbdf2; closed-loop buck 2188 → 204 ns/step) Measurement gate (counters): `n_block_evals = n_ticks × blocks in the group`; zero Python calls during a run of a graph with no `PythonBlock` (baseline from 1.3); for a 10 kHz controller on a dt = 1e-7 fixed run, block evaluations fall from one per step to one per tick (1000× fewer, by count)
- [x] 9.3 (trbdf2 runs them, the state-time law; the exact strategy refuses by name, DECISIONS G21) C blocks on `trbdf2` and on the exact strategy: same output as on the fixed engine within the engine tolerance (refused / open-loop today)
- [x] 9.4 (new, DECISIONS G34) Tick Jacobian: every block law on the `ad::` scalar; `CxxBlockChain.tick_jacobian` gives the exact ∂(state⁺, signals)/∂(state, signals, probes, params) with the side of every kink, refuses a tick ON a kink downstream, and is checked against central differences (1e-9) and the PI closed forms (`core/tests/layer2/test_block_laws_ad.cpp`)

## 10. Docs and verification
- [x] 10.1 Control guide (`docs/control-graph.md`: rates, order, delay, continuous blocks, export, insertion-order migration note) with all fenced snippets verified by `python/tests/test_doc_snippets.py` (`test_doc_snippets_run[docs/control-graph.md]` PASSED); suggested `AI_GUIDE.md`/`CHANGELOG.md`/`mkdocs.yml` entries handed off to Track 3 / coordinator to avoid merge conflicts
- [x] 10.2 ruff, pytest, ctest (`-j2`), `openspec validate --all --strict`, stub check — CLOSED: seen on the PR head a90d84b8 (2026-11-22): ruff clean, ctest 1091/1091 (Eigen 5; 17 targets on Eigen 3.4.0), pytest 7079 passed with the one failure re-pinned and its files re-run, `openspec validate --all --strict` 79 passed, stubs `--check` up to date
