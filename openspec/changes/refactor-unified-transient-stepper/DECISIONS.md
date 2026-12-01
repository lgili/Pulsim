# Decisions — refactor-unified-transient-stepper

Recorded while implementing. The proposal and design stand; each entry
says where the implementation departs from them or what it settled.

1. **Strangler order, not skeleton first.** Both drivers are edited by
   other tracks while this change runs (TR-BDF2 track 8 on
   `trbdf2_transient.hpp`, the ideal-switch and device-interface tracks
   on `run_transient.hpp`). The policies are extracted as free types
   under `core/include/pulsim/solver/step/` that the old loops call, with
   the loop bodies left in place; the loop bodies are replaced by the
   skeleton only last. Each commit names the regions of the two files it
   touched so the other tracks can merge.

2. **The byte-identity gate is local and four-part.** Baselines recorded
   on `feat/core-integration` 7ff35556 (macOS arm64, Apple clang, Eigen
   5): the golden set (21 cases with their kernel counters, i.e. the
   counter gate: factorisations, solves, cache hits, Newton counters),
   the 40-case stateful byte compare, the engines byte compare, and a
   step-identity oracle (`times` / `states` / `switch_states` hashes, the
   whole `_trbdf2_stats` dict, `commutation_events`, `dt_retries`,
   `inductor_guard_actions`, `event_iteration_count`) over the golden
   cases, the four TR-BDF2 turn-off-invariant cases and three extra
   configurations (tight TR-BDF2, restart + split on the fixed engine).
   "Byte-identical" below means all four compare equal.

3. **`StageSpec` carries what the drivers use, not the design's full
   struct.** `{formula, factor_dt, ctx_h, t_off}`: the step context the
   devices are told (`pwl::StepCtx` = `{ctx_h, formula}`), the factor key
   and where the stage ends. The design's `a`, `c2`, `c3` and `t_end`
   are added when a solve point takes the history right-hand side from
   the spec (task 2). `h_elapsed` is replaced by `t_off` (offset of the
   stage end from the step start): "the last stage's `t_off` is `h`" is
   exact in floating point, "the stage `h_elapsed` sum to `h`" is not.

4. **Each table value is the driver's own expression.** `TrBdf2::stage`
   computes `trbdf2_gamma() * h` (what `hg` was), the fixed engine's
   restart stage is `BackwardEuler::on_factor(for_dt)` with
   `ctx_h = for_dt * 0.5` (what `step_ctx.h` was). The fixed engine's
   SDIRK γs = 1 − 0.70710678118654752440 and the TR-BDF2 engine's
   γ/2 = (2 − √2)/2 are NOT unified: they differ in the last bit and
   unifying them changes results. The SDIRK(2,2) restart table is left
   for the integrator that needs it (task 15.2).

5. **The TR-BDF2 SDIRK stage keeps `StepCtx{γh, Trapezoidal}`.** Its
   linear history is backward Euler (derivative slots zeroed) but the
   step context says trapezoidal and stage 2 says `Bdf2Stage2`. Not a
   defect today: no stamp reads it, because SDIRK steps never run on a
   circuit with a stateful device (`sdirk_possible`, and a D4
   re-initialisation on such a circuit is refused,
   `update-trbdf2-post-event-restart` DECISIONS 9). Carried over
   unchanged; an `Sdirk22` table (task 15.2) must say `BackwardEuler`
   before that refusal is lifted.

6. **The controller state.** `step::ControllerState {kind, v}` is the
   snapshot's controller block: a kind tag (`None`, `Fixed`, `Lte`) and a
   flat vector in that controller's layout. `LteController::save()`
   writes `[h, h_mem_gate[0], h_mem_gate[1], pending_gate_slot,
   diode_slot (−1 = none), h_mem_diode...]`; `load()` refuses another
   kind. Names for the device-interface snapshot work
   (`add-unified-device-interface`, controller-state block):
   `SolverSnapshot::controller` of type `step::ControllerState`.
   The fixed engine needs none (its grid is `t_start + k·dt` and the
   restart count is already in the snapshot).

7. **Task 1 (one source accumulator) is a number change, so it waits.**
   The two drivers add the same terms in different association. Per
   right-hand-side row, the fixed engine computes
   `(history + b_extra_fn) + (0 + (−v_src))` (rows added in place, then
   the current waveforms, then the loss injection), the TR-BDF2 engine
   `history + ((0 + b_extra_fn) + (−v_src))` (a zeroed overlay of dense
   per-kind vectors added to the history at the end). One implementation
   must pick one association and moves the last bit of every circuit with
   both a source and a `b_extra_fn` (or a history term) on one row, on
   one engine. That belongs to the number-changing release, not to this
   refactor (proposal: "nothing moves until the legacy drivers are
   deleted"). Kept: each driver's accumulation as it is.

8. **Task 12, C++ side: the controller block rides in the snapshot
   object; it is not pickled yet.** `SolverSnapshot::controller`
   (`step::ControllerState`) is written by `run_transient_trbdf2` at the
   end of every run and loaded on a resume from a snapshot whose block is
   `Kind::Lte` (an explicit `h_init` still wins; any other kind is
   ignored, so pwl ↔ trbdf2 resumes are unchanged). The pickle format is
   being changed on `feat/core-p3-device-interface` (version 4 carries
   the tick grid); the block joins the pickle when that lands, so a
   pickled snapshot resumes as before (to tolerance). Measured, a
   TR-BDF2 run split at a time the continuous run stepped to (dt = h_max
   given, so the step bounds do not depend on the span), the second half
   resumed from the first's snapshot:

   | circuit | before (h restarts at h_max/100) | with the block |
   |---|---|---|
   | buck (PWM, diode) | first step differs, 1164 vs 1157 steps | times and states bit-identical, 1157 steps |
   | transformer | first step differs, 1004 vs 998 | bit-identical, 998 |
   | RLC + sine source | first step differs, 1004 vs 998 | times identical; states 1.2e-13 off |

   The RLC residue is the FIRST half, not the resume: its last step is
   clamped to `t_end − t`, which differs from the continuous run's `h`
   in the last bit although `t + h` rounds to the same time, so the
   first half ends 6e-15 V away. Making that exact (keep the proposal
   when `t + h` rounds to `t_end`) changes the last step of ordinary
   runs: a number change, not done here.

   What a bit-identical TR-BDF2 → TR-BDF2 resume still needs beyond the
   step memory (all in `run_transient_trbdf2`, none in the snapshot):
   the zero-time diode settle at the start of a resumed run (it probes
   and may re-decide bits the stopped run had settled; `x_sig` restarts
   as `x`), `gates_decided` / `gate_prev`, the gate-period learning
   (`gate_pulse_min`, `gate_bits`, `gate_frac`, `gate_sample_w`,
   `gate_jitter`), the probe floor learned (`h_probe_learned`,
   `last_probe_*`), the chatter guards (`chatter_*`, `held_redecide_t`),
   the restart counters (`sdirk_left`, `sdirk_event`, `reinit_left`; the
   fixed engine already carries its own as `restart_steps_left`), the
   post-event sample state (`event_sample_t`, `post_event_pending`) and
   the queue's edge cache. The buck and the
   transformer above resume bit-identically because none of these was
   live at the split; a split inside a restart window or right after an
   edge would not.

9. **Review of the controller block (fresh reviewer, 2026-11-18), fixed.**
   (a) `steady_state(engine='trbdf2')` resumed its base period from the
   warm-up snapshot (with the block) and its probe periods from
   hand-built snapshots (without it): the monodromy columns would have
   differenced two step sequences. The base period now starts from a
   hand-built snapshot too on that engine (pwl unchanged, byte for byte).
   (b) A run whose `t_end` cut its last step saved the controller's
   reaction to the cut step (down to ~h_min); it now saves
   max(that, the proposal the end cut short). (c) The gate-edge parity
   restarted at 0 in a resumed run, so the remembered post-edge step was
   applied to the other edge kind: the block now carries
   `gate_parity` (layout `[h, h_mem_gate[0..1], pending_gate_slot,
   diode_slot, gate_parity, h_mem_diode...]`) and the slot is
   `(n_gate_events + gate_parity) & 1` (0 on a fresh run: unchanged).
   (d) `load` validates (finite values, h > 0, slots in range) and
   changes nothing on refusal. (e) The FixedClock unit test compares two
   runtime expressions (a folded constant may contract differently).

10. **The skeleton exists before any engine runs on it.**
    `solver/step/stepper.hpp` is the D4 order as a function template,
    `step_once<I>(controller, body)`: poll → `begin` (instant
    processing) → `clamp(propose)` → [rollback copy] → `take` (the
    stage solves through the body's one `solve_stage(spec, s, frame)`;
    default `run_stages<I>`) → `error` → the controller's
    accept / retry / abort → `after_solve` (the event policy: accept, or
    truncate the frame and re-solve) → `commit` → `on_step`. Controllers:
    `FixedController` (the grid `t0 + k·dt`; the frame's `t1` is the grid
    point, never `t0 + h`; a step the event policy cut short is committed
    and the rest of the grid interval follows, `k` advancing only at the
    grid point; no error call and no retry branch compiled, and the
    rollback copy only when the body declares `localizes`) and
    `LteClock<I>` (the factor laws with the integrator's `err_exponent`;
    a failed solve or a non-finite error retries at h/4; below `h_min`
    aborts, rolled back). A step lands on its limit (grid point, `t_end`)
    or on the event time the body wrote, never on `t0 + h` recomputed;
    the next proposal comes from the step's full attempt, not from the
    sliver an event cut it to; a step re-solved 200 times aborts. The body is a duck-typed set of members, not a
    virtual interface (D1); the concepts `Integrator` and
    `StepController` are plain requires-expressions. Proven on a toy body
    (`core/tests/step/test_stepper.cpp`): orders 2 / 1 / 2 / 2 for
    trapezoidal, backward Euler, TR-BDF2 and SDIRK(2,2) on the fixed
    clock; both 2-stage methods under the LTE clock with a rejected first
    step; a NaN error retried; the phase order; abort before commit; the
    event truncation on both clocks (fixed: the remainder of the grid
    interval is integrated). Reviewed (fresh reviewer, 2026-11-18): the
    first version committed a cut fixed step and skipped the rest of the
    grid interval, never ended with the default `h_max = 0`, accepted a
    NaN error, took the next proposal from the event sliver, skipped the
    restore on an abort and recomputed `t0 + h` instead of landing on
    the event time; all fixed as above.
    Neither driver runs on it yet: the two loop bodies are under edit by
    three other tracks with large unmerged diffs (device interface −628
    lines of `run_transient.hpp`, ideal switch +256, TR-BDF2 track 8
    +271), so carving them into body members now would make every one of
    those merges a rewrite. They move after integration batch 13 lands.
    Planned mapping of the fixed loop (`run_transient.hpp` dynamic path):
    `poll` = the `should_continue` check; `begin` = step start through
    `mask_pre` (observer, split events, V3 snapshots); `take` = the solve
    state, the restart / split / event-iteration lambdas and the nominal
    attempt with the halving ladder (the event split stays inside `take`:
    it is pwl's sub-interval policy and continues from each event, while
    the skeleton's cut re-solves from the step start); `after_solve` =
    cycle handling and commutation records; `commit` = freeze guard,
    deferred history commit, restart bookkeeping, loss tracker accept;
    `on_step` = diagnostics, hooks, `store_every`, the structure record.
    The per-step locals that cross those members are hoisted (reset at the
    same program point) and the loop-scope lambdas defined once before the
    loop, with their text unchanged so the other tracks' hunks still apply.

11. **`steady_state(engine='trbdf2', dt=1e-7)` on the 24 V buck: not the
    step sequence; a derivative slot over a sliver step.** Reproducer:
    `probes/ss_trbdf2_sliver.py`. Every monodromy probe (relative 1e-4,
    1e-6, 1e-8) runs on exactly the base run's accepted grid, so the
    map is evaluated with a frozen step sequence already. What is not
    smooth is history slot 3, the capacitor's `i_prev` (the trapezoidal
    derivative slot, `2C/h·Δv − i_prev`): the user's `switch_fn` puts the
    edge 1e-9·T before the period boundary, TR-BDF2 lands on it, and the
    period ends with a 9.2e-15 s step (`h_post_event_min` in
    `_trbdf2_stats`; the 6.9e-14 s gap after the mid-period edge in
    `np.diff(times)` may be an event record sample, not a step), over
    which `2C/h` multiplies the rounding of `v` by ~1e10. The slot's
    column entry scales as 1/probe (a fixed jump of ~5.8e-7 A in multiples
    of one size, not a derivative). The size is ~60x below one ulp of
    `v` times `2C/h`, so the exact path of the rounding is not pinned:
    what is measured is a quantised, probe-independent jump in a slot the
    map otherwise forgets (its own column entry is 0: the slot is
    re-derived, not carried). Columns are usable only for probes 1e-4 to
    1e-6 (at 1e-8 the physical columns pick up the noise too). One
    period from the linear-solve answer moves that slot by 4.9e-3 while
    the physical slots move 1e-7. With the edges exactly on the boundary
    a second defect shows: a run resumed AT an edge time misses that edge
    (slot 0 moves −24 V in the second period), the "resume at a gate
    edge" gap of the event queue's edge cache (DECISIONS 8). Owners: the
    TR-BDF2 track (a gate edge within rounding of `t_end`, or the history
    commit after a sub-`h_min` post-edge step), the event queue (edge
    cache in the snapshot), or, without an engine change, `steady_state`
    itself (shoot on the physical slots only — capacitor `v_prev`,
    inductor `i_prev` — and let the period re-derive the derivative
    slots; the PSS owner). Not fixed here: each changes results.

12. **Bit-identical TR-BDF2 resume (task 12): measured, the settle stays,
    the rest waits for the loop.** Splits at a step time of the
    continuous run whose first half ends with the continuous step
    unchanged (no clamp effect, same state at the split; script in the
    worktree's `.scratch/resume_exact.py`, buck / RLC / bridge of
    `test_trbdf2_resume_controller.py` / an RLC with a sine source /
    `test_bridge_ground_truth._bridge`):

    | circuit | such splits | resumed run bit-identical |
    |---|---|---|
    | RLC + sine | 24 | 23 |
    | diode bridge | 2 | 2 |
    | buck, opaque `switch_fn` | 44 | 0 |
    | closed loop (`bind_pi_to_switch`) | — | refused by name: "a control graph resumes between two of its ticks" (event queue's tick origin) |

    The buck's first difference is the landing of the next gate edge
    (`1.99999802e-07` vs `1.99999800e-07`: the edge is located from the
    learned gate state, `gate_pulse_min` differs in the 14th digit) or a
    noise-held diode decision (`n_noise_held_decisions` 1 vs 2) — the
    gate-learning and hold state of DECISIONS 8, which are locals of the
    loop. Tried and refuted: carrying `x_sig` in the controller block and
    skipping the zero-time settle on a resume. It left every split above
    unchanged and broke
    `test_resume_just_before_a_gate_edge_matches_the_edge` (auto, 1 / 50 /
    1000 ulp): the settle reads the gates where the first step will
    (`t + h_min/2`), which the stopped run never did, so it is part of a
    correct resume, not a re-decision to skip. Reverted. The block grows
    when the loop's state is owned by the skeleton; the pickle carries it
    when `feat/core-p3-device-interface` defines the block (not there at
    385b4229).

13. **Slice 3a: the fixed engine's dynamic loop on the skeleton, as a
    twin; the phase map (the contract for slice 3b).** The loop body of
    `run_transient`'s dynamic path is cut, in place, into five lambdas
    that BOTH drivers call (nothing copied; each block's text moved
    only by its lambda header, so the ideal-switch track's hunks apply
    once and reach both paths). The per-step locals that cross phases
    are hoisted above them and (re)set where the body declared them
    (`commit_backward_euler`, used by take and commit, moved up with
    them). The legacy loop (`for k { if (step_cancelled()) break;
    step_begin(k); step_take(); step_after_solve(); step_commit();
    step_record(k); }`) stays the default; the twin is
    `step::run<step::Trapezoidal>(FixedController{fixed_grid, k_off+1,
    k_off+n_steps}, step::phase_body(...))`, selected only by the
    internal environment variable `PULSIM_PWL_STEPPER_TWIN=1` (read once
    per run; no option, no binding).

    | old-loop phase (dynamic path; line ranges at f69a2cbd) | skeleton slot | shared / copied |
    |---|---|---|
    | setup: IC / DC start sample 0, observer priming, `lt->begin`, `hooks->start`, restart window seed (`restart_left`), Newton round-off budget, resolution-diagnostics workspace (1574–1697) | before `run` (engine setup, not a slot) | shared (unchanged, runs before either driver) |
    | grid: `k = 1 .. n_steps−1`, `t = fixed_grid.at(k_off + k)` (1699, 1706–1709) | `FixedController` (clock = the run's `fixed_grid`, `k` global from `k_off + 1`); `begin` recomputes `t`, `t_prev` from the same clock at `f.k − k_off` | shared |
    | cancellation `should_continue` (1703) | `poll` | shared (`step_cancelled`) |
    | step start: `lt->advance`, `x_prev`, ideal-diode previous bits, observer / control ticks (queue), oracle and `b_extra_fn` jump caches reset, gate memo, the step's events (gate edges, source jumps, declared jumps; merge within `snap`), V3 rollback snapshots, `mask_pre`, unlocated-gate and overflow counters, diode combine (1710–1873) | `begin` | shared (`step_begin(k)`) |
    | — | `clamp` | identity: pwl places its events INSIDE the step (event split), never by shortening the frame |
    | solve: round-off note, `mode_solve`, `run_event_iteration` (diode event iteration + mode-selection sites), restart trigger and SDIRK(2,2) restart with the stage-2 fallback, `split_step` (sub-intervals per located event), the nominal attempt and the halving ladder (1891–2699) | `take` (returns true; a failed step throws, as the legacy loop) | shared (`step_take()`) |
    | — | `error`, retry branch, rollback copy | not compiled (`FixedController::uses_lte == false`, body does not localize) |
    | event-iteration breach (strict throw, or accept + bit resync + record), commutation records (2701–2830) | `after_solve` (never cuts: returns true) | shared (`step_after_solve()`) |
    | inductor freeze guard / clamp, deferred history commit (trapezoidal or backward Euler), restart counter, loss tracker `accept` (2832–2941) | `commit` | shared (`step_commit()`); twin adds `hooks->device_state` |
    | resolution diagnostics, `hooks->accepted`, `store_every` record, dependent-mode re-initialisation record (2943–3061) | `on_step` | shared (`step_record(k)`); twin adds `hooks->step` (R1) |
    | `++k` | `FixedController::advance` (k advances: no partial interval, `t1 == t_lim` always) | skeleton |
    | end: diagnostics finalisation, `restart_steps_left`, restart factorisations, outer catch, final snapshot `grid_step = k_off + k_reached` (3063–3075, ~3380) | after `run` | shared |
    | STATIC path (no dynamic device, 3075–3370) | not on the skeleton | the legacy loop on both settings |

    Copied: nothing of the loop; the twin's six one-line adapters
    (`tw_*`, `f.k − k_off`). For 3b (trbdf2) the map says what the
    skeleton must grow: `clamp` real (edge / crossing landing), `error`
    (`TrBdf2::lte`), the retry and rollback (the LTE clock), and
    `after_solve` cutting (localisation) — pwl needed none of them.
    Requests from other tracks, as of this slice:

    | request | slot | call |
    |---|---|---|
    | probes R1 (per accepted step, x_start + mask_start beside x_end) | `on_step` | yes, twin only: `StepHooks::step(t_prev, x_prev, mask_start, t, x, stamped_mask)`; `mask_start` (the previous stamp) copied only with a listener. Gap: pwl delivers the LEFT limit at t_prev (committed state, previous stamp); it solves no right limit at a grid-point edge (its re-initialisation happens inside the step), so the recorder's right limit at such an edge still needs a solve the engine does not make |
    | probes R2 (`on_event` after the settle) | inside `take` (pwl's events are sub-intervals of `split_step`) | no: needs a call in `split_step`, i.e. in shared code; not added |
    | probes R3 (pin currents at commit) | `commit` | via #31: a `device_state` listener calls `pwl/device_readings.hpp` |
    | device interface #31 (`on_device_state` after the histories' commit) | `commit` | yes, twin only: `StepHooks::device_state(t, x, hs)` |
    | device interface: `seed_held_machine_capacitors` hand PMSM refresh | setup (DC start), not the loop | not a slot; untouched |
    | ideal switch §6b L1–L7 | the mode helpers (`mode_lcp_site`, passivity flags) above the loop, called from `take` | shared code: applies once to both paths; not made (number changes) |
    | control graph: no queue instant at `t_end`; stamping hook `(x, h) → rows`; located crossing source | `begin` (queue) / `take` (stamping, crossing) | no |
    | high-order integrator hand-off 1–7 | variable-step slice | nothing added contradicts it (`PhaseBody` is pwl's; `run_stages` / `StageSpec` untouched) |

    Hooks only the skeleton calls are zero-cost without a listener (an
    emptiness test) and allocate nothing per step
    (`test_zero_alloc.cpp`, "fixed engine twin on the step skeleton").

    **Speed gate NOT met at first (resolved: cause and fix in 14).**
    Instructions retired per accepted step, in-process
    (`proc_pid_rusage` `ri_instructions` around `simulate()` only,
    min of 3–6 alternating runs; `.scratch/instr_inproc.py`; noise ≤ 0.2 %
    — f69a2cbd against itself reads 0.9990–1.0010):

    | case | f69a2cbd | default after | twin | default Δ | twin / default |
    |---|---|---|---|---|---|
    | buck_pwl | 3096 | 3138 | 3258 | +1.4 % | 1.038 |
    | vsi_pwl_restart | 4853 | 4966 | 5062 | +2.3 % | 1.019 |
    | vsi_pwl | 4705 | 4793 | 4894 | +1.9 % | 1.021 |
    | shockbuck_pwl | 18696 | 18724 | 18847 | +0.15 % | 1.007 |
    | rlc152_pwl | 18484 | 18494 | 18621 | +0.05 % | 1.007 |

    Gates: default ≤ 0.5 %, twin ≤ 1 %. Tried: (1) phases left to the
    inliner: default +1.9 % buck / +2.2 % VSI; (2) phases forced inline at
    both call sites: +0.4 % / +2.0 %, twin +4.4 % / +2.0 %; (3) (2) with
    the twin driver out of line: +1.0 % / +1.9 %; (4) (3) with the step
    times and `edge_restart` re-read into const locals per phase: no
    change. The default cost scales with switch / diode count (buck
    +32–42, VSI +88–113 instructions per step; none on the RLC ladder or
    the Shockley buck), so it is in per-switch work of a phase, not in the
    clock; not located. Next: compare the per-step disassembly of the
    default loop at f69a2cbd and here (`-S` of `ir_bindings.cpp`, the
    smallest TU that instantiates `run_transient`) around the
    commutation-record loop and `mask_pre`'s copy-assignment (a
    `SwitchStateMask` holds a `std::vector`; the loop body copy-
    CONSTRUCTED it per step).


14. **Slice 3a's speed cost, found: a hoisted mask's copy-ASSIGNMENT,
    and the twin's out-of-line adapters (2026-11-19; slice 3b must not
    repeat either).** Found by bisecting builds measured with the
    in-process probe (`.scratch/instr_inproc.py`, instructions retired
    per accepted step) and by the extension's disassembly (`otool -tvV`,
    the calls of the `run_transient` body). Two separate costs:

    (a) Default path. `mask_pre` was hoisted out of the loop body so
    every phase sees it. The body's `SwitchStateMask mask_pre =
    gate_at(gate_t);` (a copy-CONSTRUCTION from the reference `gate_at`
    returns into its memo: the empty heap vector costs a null test)
    became `mask_pre = gate_at(gate_t);`, a copy-ASSIGNMENT, whose
    defaulted form calls `std::vector<std::uint64_t>::__assign_with_size`
    OUT OF LINE on every copy, empty vectors included (13 such calls in
    the body against 12 at f69a2cbd). With the twin compiled out this
    one line was the whole default-path cost (buck 3141 → 3078, VSI
    4770 → 4712 once fixed). Fix at the cause:
    `SwitchStateMask::operator=(const&)` copies the two inline words
    and touches the vector only when either side holds heap words
    (the same mask bit for bit; `static_assert(kInlineWords == 2)`).
    The other per-step mask copy-assignments the PR line already had
    (`stamped_mask = mask`, `prev_gate = mask_pre`) get cheaper too, so
    the slice is also compared with f69a2cbd + the same class fix
    + fix A (the PR line + fix A, the loop this slice must equal) —
    "fair" below.

    (b) Twin. The five `tw_*` adapters were each emitted out of line
    (1200 / 1047 / 778 / 608 / 330 instructions), so the twin paid five
    calls per step and reached every hoisted local through two closure
    hops (1.038× buck, 1.019× VSI), and its out-of-line closure cost the
    default VSI loop +33 instructions per step. Fix: every adapter
    (`tw_*`, `PhaseBody`'s forwarders, `step_once`, `run`) is
    `PULSIM_STEP_PHASE` (forced inline), and EACH driver — the legacy
    loop (`run_legacy`) and the twin (`run_twin`) — is one out-of-line
    function (`PULSIM_STEP_DRIVER`, renamed from `PULSIM_STEP_TWIN`).
    The legacy loop alone in its function runs faster than inlined in
    `run_transient`'s 13k-instruction body (buck 3087 → 3034). Both
    macros are empty on MSVC, as the code base's other forced-inline
    macros (the gate is measured on clang).

    Instructions per accepted step, this tip (three runs each; f69a2cbd
    min of six; Shockley / RLC one run):

    | case | f69a2cbd | fair | default | twin / default |
    |---|---|---|---|---|
    | buck_pwl | 3080 | 3034 (3053–3056 typical) | 3040 / 3040 / 3042 | 1.0098 / 1.0096 / 1.0029 |
    | vsi_pwl | 4709 | 4693 | 4706 / 4704 / 4698 | 1.0060 / 1.0072 / 1.0077 |
    | vsi_pwl_restart | 4857 | 4843 | 4863 / 4868 / 4865 | 1.0060 / 1.0065 / 1.0079 |
    | shockbuck_pwl | 18689 | 18682 | 18652 | 1.0010 |
    | rlc152_pwl | 18499 | 18592 | 18416 | 1.0010 |

    Gates met: default ≤ f69a2cbd + 0.5 % (VSI + restart +0.2 %), and
    ≤ fair + 0.5 % (VSI +0.1–0.3 %, VSI + restart +0.4–0.5 %, the
    tightest row; buck, Shockley, RLC below it); twin ≤ 1.01× (buck 1.0098 is at the edge: the skeleton's own clock work,
    ~30 instructions per step). Noise on this loaded machine is larger
    than DECISIONS 13 measured: f69a2cbd against itself spans 0.6 % on
    the buck, and the SAME twin code moved 3050 → 3073 between two
    builds that changed only the legacy driver (code layout).

    For slice 3b (the TR-BDF2 loop): (1) a per-step object hoisted to
    cross phases turns its per-step initialisation into an ASSIGNMENT —
    check every class type's copy / move assignment for an out-of-line
    call (vector members) and prefer an in-place reset; (2) force every
    adapter between the skeleton and the phases inline and keep each
    driver ONE out-of-line function; (3) measure with the twin compiled
    out first (`if (false && twin)`): it splits the cut's cost from the
    twin's presence; (4) compare against the base with the same
    non-loop fixes, not only the PR line.

15. **Slice 3b: the variable-step loop on the skeleton, as a twin; the
    phase map (2026-11-19).** The TR-BDF2 loop body
    (`run_transient_trbdf2`, ~1,450 lines inside one `while`) is cut, in
    place, into eight lambdas that BOTH drivers call (`tb_live`, `tb_poll`,
    `tb_begin`, `tb_clamp`, `tb_take`, `tb_error`, `tb_after`,
    `tb_commit`; each block's text moved only by its lambda header, so the
    TR-BDF2 track's hunks apply once). The 21 locals that crossed phases
    are hoisted above them and (re)set where the body declared them (three
    `SwitchStateMask`s by move-assignment, `reinit_new` by `clear()`; the
    compiler listed them: `-fsyntax-only` after the cut, every
    "undeclared identifier"; a shadowing check found no phase-local that
    hides an outer name another phase uses). The legacy loop (`run_legacy`)
    stays the default; the twin (`run_twin`) is
    `step::run<step::TrBdf2>(BodyClock{tb_live, lte_ctrl, t, t_end},
    step::phase_body(tb_poll, tw_begin, tb_clamp, tb_take, tb_error,
    tb_after, tb_commit, tw_on_step))`, selected only by the internal environment
    variable `PULSIM_TRBDF2_STEPPER_TWIN=1` (read once per run).

    The inventory (`grep -n` of the loop's control transfers, a brace
    matcher for their targets; line numbers at the merge of b3bcfe32): the `while`
    has NINE exits from the straight path — `break` 2401 (cancellation),
    `break` 2727 (a singular final sliver ends the run), and `continue`
    2797 (conditioning floor: h = 4h), 2816 (Newton failure: h/4), 3021
    (non-finite: h/10), 3045 (LTE reject), 3079 (diode overrun: h/10),
    3355 / 3362 (chatter guard: probe-and-retake, then h/100), 3534
    (Newton failure on the landing: h_land/2). Every `continue` restarts
    the WHOLE body: the next attempt re-polls `should_continue`, counts
    `++steps`, re-runs the grind check, ticks, the caps and every landing
    for the new h, and nothing is rolled back — the attempt's learning
    (h, `h_cond_by_mode`, flipped diode bits, `chatter_*`, a dropped event
    sample, `sdirk_left`) is carried into the next attempt. A localised
    crossing is not a re-take either: `tb_after` solves the landing and
    COMMITS the shortened step itself (`commutated`), and the ordinary
    accept is skipped.

    | old-loop phase (lines before the cut) | skeleton slot | shared / copied |
    |---|---|---|
    | setup: options, DC / IC start, gate learning state, queue, histories, snapshot resume, lambdas (…–2396) | before `run` | shared (unchanged) |
    | loop condition `t < next(EndOfRun) − h_min && steps < max_steps` (2398) | `BodyClock::done` (= `!tb_live()`) | shared (`tb_live`) |
    | `should_continue` (2400) | `poll` | shared (`tb_poll`) |
    | `++steps`, grind refusal, ticks, monitors, `sw_now`, `h_lo`, `end_cut_h`, h clamp to `[h_lo, h_max]`, gate learning caps, `h_ctrl`, step-boundary settle (2403–2493) | `begin` | shared (`tb_begin`) |
    | tick landing, source-breakpoint landing, gate-edge landing (oracle or sampled bisection), no final sliver (2494–2649) | `clamp` (REAL: returns the landed h) | shared (`tb_clamp`) |
    | step mask, D4 entering test, SDIRK / TR stage 1, BDF2 / BE stage 2; conditioning floor and Newton failure → reject; singular final sliver → end (2651–2817) | `take` → Verdict Accept / Reject / End | shared (`tb_take`) |
    | LTE, Hosea–Shampine filter, round-off floor; non-finite → reject; forced accept (counted); LTE reject (2819–3046) | `error` → Verdict (the estimate AND the decision: the decision needs `h_lo`, the chatter window, `sdirk_event`, which are the body's) | shared (`tb_error`) |
    | crossing detection, overrun → reject, held / chatter guard, Illinois localisation on trial TRAP, the landing solve and its COMMIT + record (3048–3667) | `after_solve` → Verdict Accept (a commutated step is committed inside it) / Reject (a retake) | shared (`tb_after`) |
    | ordinary accept: history commit, `x`, `t += h`, record, `hooks->accepted`, D4 record, gate / breakpoint restart, next proposal (3669–3850) | `commit` (skipped by the body when `commutated`) | shared (`tb_commit`) |
    | — | `on_step` | twin only: the hooks (below); recording stays inside `commit` and the landing |
    | end: superseded sample, last monitors, max_steps refusal, stats (3852–3877) | after `run` | shared |

    What the skeleton grew (stepper.hpp): `Verdict::Reject` (the attempt
    is discarded; the next one starts at poll, no rollback) and
    `Verdict::End`, `StepStatus::Rejected`; `body_decides<B>()` (a body
    with `static constexpr bool decides = true`); in `step_once` a
    `decides` branch (one ATTEMPT: done → poll → begin → clamp → take →
    error → after_solve → commit → on_step; `run` loops on Accepted or
    Rejected); `BodyClock` (the body's time, end test and step memory
    `LteController`); `DecidingPhaseBody` + an 8-callable `phase_body` (the eighth is `on_step`). The
    fixed path's branch is the old `step_once` text in the `else` of an
    `if constexpr` (unchanged codegen).

    NOT grown, and why: the contract (13) expected a skeleton-owned retry
    with rollback (`save` / `restore`) and an `after_solve` that cuts and
    lets the skeleton re-take. The map says this loop has neither: its
    rejections carry state forward and re-run begin and clamp; its cut is
    solved and committed by the event policy itself. Moving the decision
    into the controller (`LteClock::on_result`) and a real rollback are a
    NUMBER change for this engine (the chatter window, the conditioning
    floor and the forced accepts are part of the decision), so they wait
    for the strategy work (task groups 14–15), not for this slice.

    Identity (this tip, macOS clang, local gate): the DEFAULT path is
    byte-identical to the merge baseline 9fb2f13e on the four compares
    (goldens incl. buck / VSI / RLC / Shockley / MOSFET / transformer
    trbdf2, stateful, engines, step sequences). The twin against the
    legacy loop, `benchmarks/tools/trbdf2_twin_identity.py`, every array
    and every stats key bit for bit: `--goldens --extra` 50/50 (7
    golden_baseline trbdf2 cases, 3 stateful rectifiers, the turn-off
    cases incl. the floating bridge, a closed loop with ticks AND a
    monitor (the monitor's call times compared too), 26 shipped examples,
    and resume across the drivers in all four combinations at two splits,
    one 1 ns after a turn-off edge, i.e. a run that ends inside the
    post-edge restart); `--reference --modes ',lcp,shadow'`: 327/327 (the 109
    reference circuits × default / 'lcp' / 'shadow'; 151 of them are the
    same refusal on both paths). A fresh reviewer found no divergence; its one
    real finding (on_step fired for an attempt that after_solve ended
    without a commit: a zero-time cascade or a retake at the same h) is
    fixed (no hook when t did not move).

    **Cost gate NOT met (default path).** Instructions retired per
    accepted step (`.scratch/instr_inproc.py`, min of 3; the base column
    is 9fb2f13e measured in the same process pattern, its own two columns
    agree within 0.06 %):

    | case | base | default | Δ | twin / default |
    |---|---|---|---|---|
    | buck_trbdf2 (events) | 10820 | 10906 | +0.80 % | 1.0016 |
    | bridge (floating bus, turn-off case) | 12577 | 12709 | +1.0 % | 0.9997 |
    | shockbuck_trbdf2 (Shockley, Newton) | 72214 | 72408 | +0.27 % | 1.0000 |

    Bisected with three builds: (A) twin compiled out (`if (false &&`):
    buck 10902, bridge 12718 — the twin's presence costs nothing, the cut
    itself does; (B) A + an inline `SwitchStateMask` move-assignment (the
    three hoisted masks are re-set by move): 10934 / 12705 — not the
    masks (reverted); (C) the legacy loop forced INLINE into the engine
    body instead of its own driver: 10964 / 12751 — worse, so rule 14 (2)
    holds here too. Remaining suspect, not yet measured: the 21 hoisted
    locals and the phase closures reached through the out-of-line
    driver's closure (reloaded after every opaque call: switch_fn, the
    solves), ~85–130 instructions per step independent of circuit size
    (Shockley's +194 is 0.27 %). Next: per-step disassembly of
    `run_legacy` against the base body (`otool -tvV`, count loads from the
    closure), then re-read hot hoisted scalars into const locals at each
    phase's top or pass them in one struct the driver owns.

    Because the gate is not met this tip is on
    `wip/core-p3-stepper-3b`, not on the track branch.

    Hooks (twin only, zero cost without a listener): R1 `StepHooks::step`
    and #31 `device_state` in on_step (after either commit). R2
    (`on_event` after the settle): StepHooks has no such member; not
    added (an API of the probes track). Event-queue request (a resume
    exactly at a gate edge misses the edge; the edge cache belongs in the
    snapshot): the cut makes it a one-place fix — the edge cache is read
    only in `tb_clamp` (`queue.next_after(edge_src, t)` and the sampled
    bisection) and written in `tb_commit` / `tb_after`, so seeding it from
    the snapshot is one statement in setup plus the snapshot field;
    behaviour not changed here.

16. **Slice 3b's speed cost, found: the out-of-line driver's closure
    hops; both TR-BDF2 drivers are forced inline (2026-11-19).** Found by
    the extension's disassembly (`otool -tvV`, base 9fb2f13e against the
    tip of 15) and two bisect builds measured with `.scratch/instr_inproc.py`.

    Cause. At the tip of 15 the legacy loop was its own out-of-line
    function (`run_legacy`, `PULSIM_STEP_DRIVER`, rule 14 (2)) with the
    phases inlined into it. Every engine local a phase touches (`t`, `h`,
    `x`, `st`, `opts`, the queue, the histories, the hoisted 21, …) is
    then reached as closure → phase closure → pointer → value: the driver
    spills its own closure pointer (`str x0, [sp, #0x68]`), keeps a few
    phase-closure pointers in callee-saved registers and RELOADS the
    captured pointer from the phase closure after every opaque call (the
    closures live in the engine frame and escape into the out-of-line
    driver, so no call can be proved not to change them). In the base the
    same access is one `ldr` off `sp`. Static histogram of the hot code
    (engine body + driver against the base body): `ldr` +342, `ldp` +197,
    `add` −329 (address formation `add xN, sp, #off` replaced by pointer
    loads), ~85–170 instructions per step. Not the masks, not the twin's
    presence (bisects A / B of 15).

    Fix. `run_legacy` AND `run_twin` are `PULSIM_STEP_PHASE` (forced
    inline into `run_transient_trbdf2`): no closure escapes, SROA removes
    them, and the locals are the engine frame's again (the engine body
    holds both loops, 26.3k instructions against 16.9k; no out-of-line
    lambda14 / 15; `ldr`:`add` back at the base's ratio). Build C of 15
    (legacy inline, twin still out of line) was WORSE because the twin's
    out-of-line closure still captured the phases, so they stayed
    escaped. The dispatch tests `!twin` first (the legacy loop is the
    fall-through: with the twin first, the twin hit the base exactly and
    the legacy loop sat at +0.4–0.6 %). Code layout only; one shared body,
    no copy of the loop. Rule 14 (2) is per engine: pwl's phases touch few
    locals and its drivers stay out of line.

    Instructions per accepted step (three runs each, min of 3 per run):

    | case | base 9fb2f13e | tip of 15 | this tip | Δ base | twin / default |
    |---|---|---|---|---|---|
    | buck_trbdf2 | 10816 / 10819 / 10824 | 10905 / 10922 / 10924 | 10854 / 10856 / 10856 | +0.35 % | 1.0001–1.0006 |
    | bridge (floating bus) | 12578 / 12591 / 12592 | 12698 / 12704 / 12709 | 12622 / 12623 / 12630 | +0.35 % | 1.0004–1.0007 |
    | shockbuck_trbdf2 | 72204 / 72205 / 72205 | 72391 / 72398 / 72414 | 72276 / 72277 / 72284 | +0.10 % | 0.9995–0.9997 |

    Gates met: default ≤ base + 0.5 %, twin ≤ 1.01× default. The fixed
    engine re-checked on the same two binaries (default unchanged; its
    codegen does not see the `decides` branch; tip vs base, min of 3): buck_pwl 3034 vs 3034,
    vsi_pwl 4703 vs 4707, vsi_pwl_restart 4863 vs 4864. Its twin / default
    on buck_pwl is 1.012 on BOTH (vsi 1.006–1.008): over 14's 1.01 since
    the merge of `fix/ci-147-l`, not this slice — open for the pwl twin.

    For the default-switch slice: the twin path IS the cheaper of the
    two when it is the fall-through (twin-first build: bridge 12580 = base,
    buck 10838 = +0.2 %), so making `step::run<TrBdf2>` the only driver is
    expected to cost nothing; measure it with the legacy loop deleted, not
    beside it. The inline macros are empty on MSVC and their placement on
    lambdas is compiled by Apple clang only: Linux / Windows unverified.
    Reviewer (fresh, read-only): no divergence; nits — a `Retry` / `Abort`
    verdict would stop the twin where legacy continues (no phase returns
    either), and `BodyClock::frame()` is sized from the proposal before
    `begin` changes `h` (no phase reads the frame).

17. **Slice 3c: the skeleton driver is THE driver on both engines; the
    static path on the skeleton; probes R2 (2026-11-19).** No number
    changes by construction: the default now calls the same phase
    lambdas through `step::run<…>` instead of the old loop.

    Switch. `run_transient` (dynamic AND static path) and
    `run_transient_trbdf2` call the skeleton driver unless the internal
    environment variable `PULSIM_PWL_STEPPER_LEGACY=1` /
    `PULSIM_TRBDF2_STEPPER_LEGACY=1` selects the old loop (read once per
    run; no option, no binding, no engine name — the brief overrides the
    design's public `pwl-legacy` / `trbdf2-legacy` names, which stay
    unbuilt; tasks 6.4 / 8.3 are done without them). The slice-3a/3b
    `…_STEPPER_TWIN` variables are accepted and ignored (nothing reads
    them; a script that sets them now compares the skeleton with itself).
    The skeleton is the dispatch's fall-through on both engines. The
    identity tools keep their names; `twin(on)` now clears / sets the
    LEGACY variable.

    Static path (no capacitor / inductor: a cache built at dt = 0, i.e.
    the raw `run_transient` binding; `simulate()` never reaches it). Its
    loop body is cut in place into `st_begin(k)`, `st_take()`,
    `st_after(k)`, `st_record(k)` (nothing to commit). Sample 0 (the first
    solve, `hooks->start`) runs before the skeleton's steps, as the dynamic
    path's IC sample; the skeleton runs k = 1 .. n_steps − 1 on the same
    `FixedController`. The static path never polled cancellation and still
    does not (`poll` is `true`). Both static drivers are forced inline into
    `run_transient` (out of line they cost +1.3–1.7 % per step on a 2.3k
    instruction step: the same closure hops as DECISIONS 16).

    Hooks, in the shared phases (both drivers) on the fixed engine; one
    test per step without a listener: the start mask for R1 / R2 is copied
    at the END of the previous step's record (under `hook_mask`), #31
    `device_state` moved into the record's existing `if (hooks)` before
    `accepted` (still after the commit; nothing between them changes x or
    the histories). TR-BDF2 keeps R1 / #31 in the skeleton's `on_step`
    (its legacy loop does not call them). R2 `StepHooks::on_event(t,
    x_left, mask_left, x_right, mask_right)`:
    TR-BDF2 at a gate edge (in `restart_after_gate_event`, after the
    settle: the committed solve at t under `x_mask`, the settled probe
    under the new stamp) and at a diode landing that commutated (the
    landed solve under the step's mask, the cascade's last probe).
    Fixed engine at the end of a step whose stamp differs from the
    start's: t = t_prev, x_left the committed state there under the old
    stamp, x_right the step's end under the new one (a bracket within one
    dt: pwl solves no right limit at the instant). Not reported (listed in
    step_hooks.hpp): TR-BDF2 edges with `refresh_after_event` off, a
    failed probe, entry into a dependent mode; fixed-engine changes that
    revert inside one step; a seeded start's first step (its stamp is a
    guess: `mask_start_known` from `stamped_known`, from the reviewer);
    the static path. Test: `test_switch_state_record.cpp` "Step hooks on
    the default driver" (fixed / TR-BDF2): every R2 side satisfies its own
    mask's device laws, gate events sit on (TR-BDF2) or within dt of
    (fixed) an edge, at least one right side violates the left mask's
    laws; R1 chains (fixed: always; TR-BDF2: the gate edge's restart
    commits inside the landing step's commit, so the chain does not break
    and that step's x_end is the post-edge state — the edge's left limit
    is R2's); #31 once per R1.

    **Cost gate NOT met on the fixed engine (trbdf2 met).** Instructions
    retired per accepted step (`.scratch/instr_inproc.py`, min of 3 per
    run; OLD = the starting tip 67fef260's default, the legacy loop, three
    runs; NEW = this tip's default, the skeleton).

    | case | OLD (3 runs) | NEW (3 runs) | NEW / OLD (min) |
    |---|---|---|---|
    | buck_pwl | 3034 / 3040 / 3042 | 3078 / 3077 / 3077 | 1.0140 |
    | vsi_pwl | 4698 / 4703 / 4706 | 4736 / 4741 / 4741 | 1.0082 |
    | vsi_pwl_restart | 4861 / 4868 / 4866 | 4907 / 4905 / 4901 | 1.0083 |
    | shockbuck_pwl | 18639 / 18643 / 18649 | 18676 / 18677 / 18675 | 1.0020 |
    | rlc152_pwl | 18395 / 18437 / 18428 | 18496 / 18590 / 18549 | 1.0055 |
    | static_pwl (raw binding, dt = 0 cache, 4 diodes + switch) | 2301 / 2317 / 2304 | 2304 / 2304 / 2304 | 1.0015 |
    | buck_trbdf2 | 10860 / 10859 / 10862 | 10863 / 10860 / 10864 | 1.0001 |
    | bridge_trbdf2 (floating bus) | 12633 / 12627 / 12649 | 12640 / 12638 / 12633 | 1.0004 |
    | shockbuck_trbdf2 | 72298 / 72286 / 72300 | 72258 / 72274 / 72270 | 0.9996 |

    The legacy loop of the same final build (the `twin` column with the
    LEGACY variable) reads buck 3045–3047, VSI 4704–4711: the shared-phase
    hooks cost the legacy loop ~+5–10 per step (one test per step), the
    skeleton driver itself another ~30.

    What was tried on pwl, each a build measured the same way (buck_pwl
    NEW, legacy loop of the same build in brackets; OLD 3034–3042):
    (s1) switch only, drivers out of line, R1/#31 in the skeleton adapters:
    3064 [3039]; (s3) + `FixedController::advance_whole` (frame times dead,
    `partial` constant): 3066 [3040], no change; (s4) both drivers forced
    inline (3b's layout): 3086 [3086] — worse for both, rule 14 (2) holds
    for pwl; (s5) drivers out of line, hooks moved into the shared phases
    so the skeleton driver's closure holds only the phases: 3055 [3055];
    (s6) one hook test per step: 3066 [3045]; (s7) a `whole_steps` fast
    path in `step_once` (the legacy loop's shape): byte-identical code to
    s6 (the generic path already folds), reverted with advance_whole.
    Disassembly (`otool`/`objdump` of the two out-of-line drivers, s6/s7):
    same size (4298 vs 4234 instructions) and callee set, but the skeleton
    driver reloads from the stack 253 times against the legacy loop's 152
    (`ldr x, [sp…]`; ldr total 1032 vs 943): register pressure from the
    skeleton's live state (clock counter and bound, the body's references,
    `k_off`), ~20–30 instructions per step — the same signature 3a found.
    Not removed in this slice. Also: identical code moves by ±0.7 % between
    builds that change unrelated code (layout), so the pwl gate sits at the
    noise floor; the honest reading is "skeleton +0.5–1.1 % on buck,
    +0.6–0.8 % on VSI, ≤ 0.5 % elsewhere". Next: give `FixedController` a
    loop-shaped `run` overload (k in a register, the bound a const local)
    or measure with the legacy loop deleted (its presence shapes the
    allocator, 3b's lesson).

    Engine function sizes (instructions, `nm` + c++filt): `run_transient`
    body 9252 → 12389 (+34 %: both static drivers now inline in it), the
    two out-of-line dynamic drivers 4204 / 4089 → 4298 / 4234;
    `run_transient_trbdf2` 26346 → 26418.

    Not done in this slice: the deletion of the legacy loops (next slice,
    after CI compiles this on GCC, Clang + libc++ and MSVC; the inline
    macros are empty on MSVC and their placement on lambdas is compiled by
    Apple clang only); the decision / rollback in the controller (groups
    14–15); a public `integrator=` option. Because the pwl cost gate is not
    met this tip is on `wip/core-p3-stepper-3c`, not on the track branch.


    Identity (this tip, macOS clang, local gate): default AND both-legacy
    byte-identical to the starting tip 67fef260's default on the four
    compares (goldens, stateful, engines, step sequences);
    `pwl_twin_identity.py --goldens --reference` 379/379;
    `trbdf2_twin_identity.py --goldens --extra` 50/50 (resume across the
    drivers, four ways) and `--reference --modes ',lcp,shadow'` 327/327.
    Static path (`.scratch/static_identity.py`: rectifier ± switch,
    `store_every=3`, the discontinuity rule, shadow, lcp, strict (a
    refusal, same on both), PWM source, cancellation, one step): skeleton
    vs legacy 11/11 bit for bit, and the new default 11/11 against the
    starting tip's binary.

    Reviewer (fresh, read-only, opus medium): no divergence of result,
    record or snapshot from the default switch — `store_every`,
    cancellation (`k_reached` / `grid_step`), resume across drivers,
    exceptions (no skeleton rollback, nothing driver-specific after the
    call), the static cut verbatim (n_steps 0 / 1 identical). Findings
    fixed: R2 at a seeded start's first step reported a guessed stamp
    (now `mask_start_known`); R2's unreported cases documented in
    step_hooks.hpp. Accepted: TR-BDF2's R1 / #31 stay skeleton-only (its
    legacy loop is silent); the `…_TWIN` variables are silently ignored.

18. **Slice 3c verified and landed; the pwl cost (2026-11-19).**

    Verification of b6600dd4 as it stood (owed by 17):
    - C++ targets `pulsim_core_step_tests` / `_dsed_tests` / `_perf_tests`,
      Eigen 5 and Eigen 3.4.0: all pass (step 27 cases / 518 assertions,
      dsed 128 / 36567 — the two new "Step hooks on the default driver"
      cases included — perf 13 / 2089, the edited zero-alloc case included).
    - pytest (repo root): default 5560 passed / 108 skipped / 8 xfailed;
      the same in each of PULSIM_PWL_STEPPER_LEGACY=1,
      PULSIM_TRBDF2_STEPPER_LEGACY=1 and both; `pytest -m reference` 377;
      `reference_status` exit 0; examples (PULSIM_RUN_EXAMPLES=1) 136;
      openspec strict 78/78; stubs and ruff clean. Static path 11/11.
      Nothing failed; nothing to fix.

    Cost, measured again (`.scratch/ab2.sh`: the old binary and the new
    interleaved in separate processes, default path only, each run the min
    of 6 simulate() calls; three runs; OLD = 67fef260 rebuilt from
    `git archive` with the same flags):
    | case | OLD | b6600dd4 | ratio |
    | buck_pwl | 3030/3034/3036 | 3056/3078/3069 | 1.0087 |
    | vsi_pwl | 4702/4702/4698 | 4739/4741/4737 | 1.0084 |
    | vsi_pwl_restart | 4867/4868/4861 | 4907/4904/4901 | 1.0082 |
    | shockbuck_pwl | 18633/18632/18623 | 18661/18658/18660 | 1.0019 |
    | rlc152_pwl | 18487/18446/18428 | 18488/18495/18429 | 1.0001 |

    Experiment (a), legacy fixed-step drivers (dynamic AND static) DELETED
    (throw-away build of b6600dd4 minus `run_legacy` / `st_run_legacy` /
    the env read), same harness:
    | buck_pwl | OLD 3040/3040/3024 | (a) 3076/3074/3076 | 1.0164 |
    | vsi_pwl | 4704/4702/4710 | 4741/4739/4748 | 1.0080 |
    | vsi_pwl_restart | 4866/4867/4871 | 4902/4904/4908 | 1.0072 |
    | shockbuck_pwl | 18626/18644/18643 | 18674/18660/18677 | 1.0018 |
    | rlc152_pwl | 18467/18472/18491 | 18483/18464/18499 | 0.9999 |
    The gap does not close: not an artefact of carrying both drivers.
    Disassembly (b6600dd4, `objdump` of the two out-of-line dynamic
    drivers): the skeleton driver's prologue loads its closure's nine
    captures (the five phase closures, cancellation, k_off, the grid,
    n_steps) ONCE, because the `tw_*` adapters and the PhaseBody are locals
    of the driver whose reference members SROA turns into SSA values; nine
    values live across the whole loop take the callee-saved registers, and
    they are spilled and reloaded from four stack slots 112 times (sp+0x98
    alone, the take phase's closure, 58). The legacy loop reaches the same
    closures through its one spilled `this` (21 reloads of sp+0x58). Stack
    reloads 202 vs 101.

    (b) b12 = adapters + PhaseBody built OUTSIDE the driver (its closure
    captures the body, the grid, k_off, n_steps; the body is memory the
    driver reaches through one pointer, as the legacy loop reaches its
    closures) + FixedClock::k0 (the skeleton's clock counts the run's own
    step k, so no adapter subtracts k_off): skeleton driver 4176
    instructions (legacy 4238), stack reloads 86 (legacy 101).
    | buck_pwl | OLD 3039/3030/3037 | b12 3060/3041/3059 | 1.0038 |
    | vsi_pwl | 4701/4702/4702 | 4721/4722/4722 | 1.0042 |
    | vsi_pwl_restart | 4867/4867/4866 | 4883/4887/4882 | 1.0033 |
    | shockbuck_pwl | 18630/18624/18624 | 18666/18654/18644 | 1.0011 |
    | rlc152_pwl | 18461/18452/18448 | 18471/18448/18468 | 1.0000 |
    b5 = b12 with the tw_* adapters removed: `step::IndexPhaseBody` (in
    stepper.hpp) holds the loop's OWN phase callables and calls them with
    the clock's step (`begin(f.k)`, `record(f.k)`, poll = !cancelled):
    driver 4170 instructions, 925 ldr (legacy 4238 / 945), 86 stack
    reloads (legacy 101).
    | buck_pwl | OLD 3039/3019/3032 | b5 3054/3053/3034 | 1.0051 | (b12 same round 3052/3055/3058, 1.0111)
    | vsi_pwl | 4702/4701/4702 | 4717/4716/4717 | 1.0032 | (b12 1.0039)
    | vsi_pwl_restart | 4868/4866/4867 | 4879/4881/4879 | 1.0027 | (b12 1.0037)
    | shockbuck_pwl | 18628/18635/18631 | 18648/18660/18650 | 1.0011 |
    | rlc152_pwl | 18446/18442/18473 | 18478/18440/18453 | 0.9999 |
    Skeleton vs legacy loop INSIDE the b5 build (same binary): buck
    3058/3049 vs 3028/3049, VSI 4714/4717 vs 4715/4712 — the skeleton
    driver now costs nothing over the legacy loop; what remains against
    OLD is shared by both drivers (the shared-phase hooks of 3c).
    Re-check, OLD vs b5: static_pwl 2300.2 vs 2299.2 (0.9996),
    buck_trbdf2 10855.8 vs 10857.8 (1.0002), bridge_trbdf2 12621.5 vs
    12631.0 (1.0008), shockbuck_trbdf2 72271.6 vs 72255.8 (0.9998).

    THE GATE, two independent builds per side (the second of each with a
    layout shake: a small used function prepended to python/bindings.cpp),
    interleaved, min of 3 runs each:
    | case | OLD | OLD shaken | NEW (b5) | NEW shaken | NEW/OLD | NEWs/OLDs |
    | buck_pwl | 3035.7 | 3036.1 | 3049.8 | 3050.6 | 1.0046 | 1.0048 |
    | vsi_pwl | 4701.7 | 4699.2 | 4716.5 | 4717.1 | 1.0031 | 1.0038 |
    | vsi_pwl_restart | 4864.0 | 4863.5 | 4882.0 | 4878.7 | 1.0037 | 1.0031 |
    | shockbuck_pwl | 18639.3 | 18639.7 | 18656.0 | 18654.0 | 1.0009 | 1.0008 |
    | rlc152_pwl | 18454.7 | 18441.7 | 18426.4 | 18405.4 | 0.9985 | 0.9980 |
    Gate met on every case on both pairs (buck the tightest, +0.46-0.49 %).

    What changed (b5, this tip): `step::IndexPhaseBody` / `index_phase_body`
    in stepper.hpp; `FixedClock::k0` (default 0, so every existing clock is
    unchanged; test_controllers checks the offset clock is the same
    expression on the same grid point); run_transient builds the body
    outside `run_twin` and runs the clock on the run's own k (dynamic and
    static path). The phases, the legacy loop and every number are
    unchanged. The hooks' no-listener cost is one test per step (`if
    (hook_mask)`, a run-invariant flag; the record phase's `if (hooks)` was
    there before), shared by both drivers; not specialised further (the
    whole remaining residual, buck +0.46 %, is within the gate).

    Reviewer (fresh, read-only, opus medium) on 67fef260..this tip: no
    divergence of results, records, stats, snapshots, exceptions,
    cancellation (`k_reached` / `grid_step`), resume across drivers,
    `store_every` (the phases get the run's own k as before), the static
    path (n_steps 0 / 1 / 2). Noted, accepted: TR-BDF2's R1 / #31 fire on
    the skeleton only (as 17 recorded), so its LEGACY switch drops them
    while pwl's does not; on a TR-BDF2 commit that also commits a post-edge
    probe, two rows / two `accepted` but one `step` / one `device_state`;
    hook order differs between the engines (pwl `device_state` before
    `accepted`; TR-BDF2 R2 before the landing row, pwl after); latent:
    `FixedController::advance` never advances k on a NaN grid point (the
    old `for` always ended) — unreachable today (`valid()` requires finite
    `t_start` / `dt`, the snapshot origin is checked); the zero-alloc test
    leaves `PULSIM_PWL_STEPPER_LEGACY=0` set (harmless).

    The committed tip itself (a third NEW build: b5 + comments), same
    harness, min of 3: buck_pwl 3036.3 → 3050.5 (1.0047), vsi_pwl 4696.1 →
    4710.5 (1.0031), vsi_pwl_restart 4860.3 → 4874.0 (1.0028), shockbuck_pwl
    1.0008, rlc152_pwl 1.0009, static_pwl 0.9996, buck_trbdf2 1.0000,
    bridge_trbdf2 1.0008, shockbuck_trbdf2 0.9998.

    Identity (this tip, macOS clang, LOCAL gate): default AND both-legacy
    byte-identical to 67fef260's default on the four compares (goldens,
    stateful, engines, step sequences; baselines recorded with the old
    binary); `pwl_twin_identity.py --goldens --reference` 379/379;
    `trbdf2_twin_identity.py --goldens --extra` 50/50 and `--reference
    --modes ',lcp,shadow'` 327/327; static path 11/11; the twin tests
    24 passed / 1 skipped.

    Lands on `feat/core-p3-stepper` with the legacy loops KEPT (behind the
    internal variables) until CI has compiled the skeleton's inline macros
    on GCC, Clang + libc++ and MSVC (empty on MSVC; placement on lambdas
    compiled by Apple clang only: Linux / Windows unverified). Their
    deletion is prepared on `wip/core-p3-stepper-delete-legacy` if it
    exists (not for integration until the orchestrator says so).

19. **Deletion of both legacy loops, prepared (2026-11-19; NOT for
    integration until CI has compiled the skeleton's inline macros on GCC,
    Clang + libc++ and MSVC).** Branch `wip/core-p3-stepper-delete-legacy`
    on top of the slice-3c tip (DECISIONS 18).

    Deleted: the fixed engine's `run_legacy` (dynamic) and `st_run_legacy`
    (static), the TR-BDF2 `run_legacy`, both environment reads
    (`PULSIM_PWL_STEPPER_LEGACY`, `PULSIM_TRBDF2_STEPPER_LEGACY`; a script
    that still sets them now runs the skeleton), and the two Python twin
    tests (`test_pwl_stepper_twin.py`, `test_trbdf2_stepper_twin.py`: with
    one driver they compared it with itself). Kept, owed to the integration
    of this branch: the identity tools `pwl_twin_identity.py` /
    `trbdf2_twin_identity.py` (they now compare the skeleton with itself;
    delete or repoint them), the zero-alloc case's `set_pwl_twin` (sets a
    variable nothing reads; the case still holds, both iterations run the
    skeleton; NOT recompiled on this branch).

    Identity, with no twin left: the default of this branch against the
    stored OLD baselines (67fef260's default): byte-identical on the four compares (goldens, stateful, engines, step sequences); `pytest -m reference` 377 passed; full pytest on the branch tree 5535 passed / 108 skipped / 8 xfailed (the 25 twin tests gone; one skip more than expected, not yet identified). Cost
    (instructions per step, OLD vs this branch, min of 3): buck_pwl 3035.8 → 3050.5 (1.0048), vsi_pwl 4700.9 → 4714.3 (1.0029), vsi_pwl_restart 4865.2 → 4881.3 (1.0033), shockbuck_pwl 1.0009, rlc152_pwl 0.9996, static_pwl 1.0009, buck_trbdf2 0.9994, bridge_trbdf2 1.0000, shockbuck_trbdf2 0.9997 — the same as the 3c tip with the loops kept (one build; no shake build of this branch).

20. **Slice 3d: both legacy loops deleted; the identity gate is a stored
    baseline (2026-11-19).** Branch `feat/core-p3-stepper-3d` from the PR
    head 39450607 (CI green there on GCC 13, Clang + libc++, MSVC,
    macOS), `wip/core-p3-stepper-delete-legacy` (1e8d9ad1, DECISIONS 19)
    merged on top with no conflict.

    The identity tools. `pwl_twin_identity.py` / `trbdf2_twin_identity.py`
    toggled the deleted variables, so they compared the skeleton with
    itself. Repointed, not deleted (they hold the case lists and the
    fingerprint): renamed `benchmarks/tools/pwl_identity.py` /
    `trbdf2_identity.py`, `record DIR` at the base commit writes a SHA-256
    of every array (dtype, shape, bytes) and the repr of every other public
    result attribute per case, `compare DIR` at the tip checks them (a
    refusal is recorded as its type and message). Cases: goldens, the
    reference set × pwl / pwl+restart / pwl+split, the static path's eleven
    cases (new `--static`, the slice-3c static identity set), trbdf2
    goldens, reference × '' / lcp / shadow, the extra set (stateful
    rectifiers, turn-off cases, ticks + monitor, examples, a resume at two
    split points: one case each, the four twin combinations are gone).
    The zero-alloc case "fixed engine on the step skeleton" no longer sets
    the variable and no longer compares a run with itself (it compared the
    skeleton with itself since 1e8d9ad1); it keeps the hook counts, the R1
    start-state check and the no-per-step-allocation bound.

    Dead code found by the deletion: none in code. `PULSIM_STEP_DRIVER`
    stays (the fixed engine's driver is still out of line, DECISIONS 14 /
    18); `PhaseBody` stays (the static path builds one); every phase is
    still called. Comments that described two drivers were fixed
    (`stepper.hpp` macro rationale and the two body comments,
    `run_transient.hpp` hooks / driver / static-path comments,
    `trbdf2_transient.hpp` phase and hook comments, `StepHooks::step` "skeleton
    only (the fixed engine's twin today)"). Left as they are, to keep the
    other tracks' merges easy: the lambda names `run_twin` (both engines)
    and `st_run_skeleton`. No behaviour moved (the reject / forced-accept /
    chatter decisions stay in the body: task groups 14–15).

    Identity (macOS clang, Eigen 5, pybind11 3.0.1, LOCAL gate), one
    baseline set recorded with the PR head's own build BEFORE the merge:
    byte-identical on goldens (with their counters), stateful (incl. the
    four `everything_*` cells), engines (35), step sequences (28),
    `pwl_identity.py --goldens --reference --static` 390/390 (52 goldens
    + 109 × pwl / pwl+restart / pwl+split + 11 static) and
    `trbdf2_identity.py --goldens --reference --extra --modes ',lcp,shadow'`
    371/371 (refusals included: 152 cases record the same refusal). The
    tools' own determinism was checked first: the PR head's build against
    its own baseline, 63/63, 44/44, 108/108 (a reference subset) and
    327/327.

    Cost, instructions retired per accepted step, default path
    (`.scratch/ab2.sh` + `instr_inproc.py`: the two builds interleaved in
    separate processes, each round the min of 3 calls; three rounds):
    | case | PR head 39450607 | tip | ratio (min/min) |
    | buck_pwl | 3091/3087/3092 | 3088/3090/3096 | 1.0003 |
    | vsi_pwl | 4766/4774/4775 | 4766/4766/4770 | 1.0000 |
    | vsi_pwl_restart | 4927/4930/4938 | 4926/4925/4933 | 0.9996 |
    | static_pwl | 2296/2297/2296 | 2301/2300/2300 | 1.0017 |
    | buck_trbdf2 | 10990/10988/10994 | 11000/11001/11003 | 1.0010 |
    | bridge_trbdf2 | 12769/12781/12780 | 12800/12813/12791 | 1.0017 |
    All within the 0.5 % gate. Function sizes (arm64 instructions, `nm`
    distance): `run_transient` body 12197 → 10743 and its out-of-line
    drivers 4158 + 4090 → 4090 (the legacy driver gone);
    `run_transient_trbdf2` 25071 → 16665 (it carried both inlined
    drivers).

    Reviewer (fresh, read-only, opus medium) on the deletion: no
    behaviour difference in any of the three drivers (loop bounds,
    cancellation — the static path never polled and still does not —,
    call order, post-loop code). The one side effect in exactly one driver
    was the skeleton's (TR-BDF2 `device_state` / `step` hooks), so nothing
    a caller relied on went. Latent: the legacy TR-BDF2 loop `continue`d
    on `Abort` / `Retry` where the skeleton stops; no phase returns them
    today. Stale comments it listed are fixed above; the zero-alloc case
    and the identity tools were the tests that had lost their meaning.
    The TR-BDF2 ticks + monitor circuit that only the twin test ran is in
    `trbdf2_identity.py --extra`; `test_monitor_kind.py` and
    `test_tick_phase_resume.py` run monitors / ticks on trbdf2.

    Verification of this tip (extension rebuilt with the pinned pybind11
    3.1 for the stub check; the byte compares and the cost above ran on a
    pybind11 3.0.1 build of both sides): full pytest 5602 passed / 107
    skipped / 8 xfailed (PR head per STATE: 5626 / 108 / 8; the deleted
    twin tests were 24 passed + 1 skipped); `pytest -m reference` 382;
    `reference_status` exit 0, REFERENCE_STATUS.md unchanged; examples
    (`test_examples_claims.py`, PULSIM_RUN_EXAMPLES=1) 136; openspec strict
    78/78; stubs `--check` and ruff clean. C++ targets step (32 cases),
    dsed (136), perf (13; the edited case alone 6 assertions), sim (8),
    layer4_v3 (29), layer5_v2 (37), layer5_v3 (33): all pass on Eigen 5.0.1
    AND Eigen 3.4.0. Not built: the other targets that include the loop
    headers (layer2, layer4*, layer5, layer5_v1, layer5_v4, showcases,
    sources, builder, yaml, thermal, benchmarks); full ctest not run on
    this tip (integration tree).

    Hunks left in the two loop files against 39450607 (deletions and
    comments only): run_transient.hpp -1576 (env read), -1706 (comment),
    -1734 (comment), -3153 (comment), -3169 (legacy driver + dispatch),
    -3213 (comment), -3506 (static legacy driver), -3526 (comment), -3543
    (static dispatch); trbdf2_transient.hpp -2400 (env read + comment),
    -2431 (comment), -3920 (legacy driver + comments), -3976 (dispatch).

    Owed to the integration: the PR head moved to b28f1e57 while this
    slice ran; its `python/tests/test_recorders.py:21-22` skips trbdf2
    in-loop feeds under PULSIM_TRBDF2_STEPPER_LEGACY=1, a variable nothing
    reads after this slice: delete those two lines when merging.

21. **Groups 0–1 (2026-11-26): the baseline is the branch point; only the
    source terms are shared.** Baseline recorded on `400011ee`
    (`feat/core-integration-next`), not on `main` (the integration tree is
    where these engines live; DECISIONS 2): the compare suites of
    DECISIONS 20 (goldens with counters, stateful, engines, step
    sequences, seam, pwl identity 399 cells, trbdf2 identity 380 cells,
    DSED bit identity default + shadow, AC, residuals, recorders, loss,
    sensitivity, PSS, exact outputs), instructions per accepted step
    (`h/instr1.py`, LTO off both sides) for the cost and the peak RSS of
    one `python/bindings.cpp` compile for the build. DECISIONS 7 stands
    for the WHOLE right-hand side: the three callers keep their own
    association of history, `b_extra_fn` and sources. What is one
    implementation now is the source part, `step::SourceAccumulator`
    (`solver/step/source_accumulator.hpp`): the fixed engine's per-row
    `b[row] += 0 + (−v)` lists, which the fixed engine had already proved
    equal to the dense per-kind passes (update-fixed-step-loop-
    bookkeeping). The TR-BDF2 overlay and the DSED adapter's
    `build_time_varying_b_extra_` drop their dense passes for it; equal
    bit for bit because their target is a zeroed buffer (plus
    `b_extra_fn` on TR-BDF2), never −0.0, so `b + (+0.0)` on the rows a
    source does not own was always the identity. The fixed engine's
    current-waveform adds (one of them subtracts) stay on the dense helper
    they already shared with the other two.

22. **Group 2: the solve point is the step context plus the engine's
    dispatch; `StepperCore::solve_stage` is a free function.** The
    design's `solve_stage` folds in the history right-hand side and the
    sources; doing that moves bits (DECISIONS 7) and needs the engines'
    state in one object (group 3 holds only the histories). Shipped:
    `step::solve_stage(ctx, StageSpec, t_end, dispatch)` (sets the
    devices' step context from the stage table, then runs the engine's
    dispatch, which builds its right-hand side and solves) and
    `step::dispatch_solve(nonlinear, linear, newton)`, both forced
    inline (`solver/step/stepper_core.hpp`). TR-BDF2: `trap_solve` (every
    probe, landing, settle and event trial goes through it) calls
    `solve_stage`; `solve_dispatch` (the stage solves, the record solve
    and the ESDIRK stages call it directly, with the context set at the
    stage start as before) is `dispatch_solve`. Fixed engine: the event
    iteration's three inline solves (linear + two Newton) are one
    `solve_point` lambda over `mode_solve` and `dispatch_solve`; the
    retry sub-steps and the sub-step correction reach it through
    `run_event_iteration`, which keeps setting `step_ctx` once per call
    (the mode settle reads it before the first solve). Every remaining
    direct call carries a role tag that `test_single_solve_point.py`
    checks: `factor-reuse` (noise floor, mode judge, LTE filter: solves on
    an existing factor that produce no state) and `solve-exempt` (the V0
    overload, deleted by task 11.1; the static path, which has no
    stateful device; the right-limit restart line's linear re-solve,
    which runs outside the event iteration on its own BE right-hand
    side). Moving those three onto the solve point is not an extraction:
    each has its own counters and right-hand side.

22a. **Group 2, fixed engine: the event iteration's solve point is written
    out, not a dispatch lambda.** The `solve_point` lambda of DECISIONS 22
    (over `mode_solve` and `dispatch_solve`, forced inline) was
    byte-identical but cost +0.80 … +1.11 % instructions per accepted step
    on every fixed-engine case (gate 0.5 %). Shipped instead, in
    `run_event_iteration`: one `if (nl_refresh_effective)` whose Newton
    branch picks the segment (nominal, or the off-nominal companion it
    assembles) and makes ONE tagged `solve_with_newton_b_extra` call (the
    two Newton calls merged), and whose linear branch stays the inline
    three-way choice it was (restart factor count, memoised nominal
    segment, `solve_at`), tagged `solve-point`; `mode_solve` is no longer
    forced inline. Same calls with the same arguments in the same order:
    byte-identical on every suite, and the fixed engine is back to group 1
    (buck_pwl −0.30 %, vsi_pwl −0.04 %, the restart rows −0.25 / −0.02 %
    vs base). The fixed engine therefore has seven `solve-point` lines
    (mode_solve 3, event iteration 1 + 3), not one dispatch; TR-BDF2 keeps
    `solve_stage` / `dispatch_solve`, within the gate. Compile memory of
    `python/bindings.cpp`: the 3.76 GB of `rss_before.log` does not
    reproduce with today's compile command; measured the same way on the
    same day, base 400011ee 4.20 GB, group 1 4.07 GB, the lambda version
    4.12 GB, this one 4.18 GB — within ±3 % of base, no regression.

23. **Group 3: commit, rollback and seeding are four free function
    templates, not a `StepperCore` object.** `step::commit(history,
    devices, x, h, formula)`, `step::snapshot_into(history, devices, h, d)`,
    `step::restore(history, devices, h, d)` and `step::seed(history,
    devices, x)` (`solver/step/stepper_core.hpp`) are each exactly the
    adjacent pair of calls the drivers made, linear companions first, with
    explicit arguments (no object holding references, no captured state;
    the group-2 lambda showed what a closure costs in the step loop,
    DECISIONS 22a). Replaced: every ADJACENT pair — fixed engine 4 commits
    (`commit_backward_euler`, `commit_trap`, the sub-step commit, the step
    commit), 4 snapshots, 13 restores, the DC-point seed; TR-BDF2 the
    probe-landing commit. Left as they are, on purpose: pairs whose two
    halves are not one moment — the `initial_state` seeds (the stateful
    histories are built between the two), single-history snapshots and
    restores (the restart line, the LTE filter, the record replays, the
    stage snapshots), the restart line's `hs.restore` under its own
    condition, and the TR-BDF2 stage commits (`commit_trbdf2` /
    landing-specific history updates with `hs.commit` lines further on).
    Byte-identical on every suite; cost within gate (vsi_pwl +0.32 %,
    the rest ≤ +0.28 % vs base).

24. **Group 4: the TR-BDF2 restart estimate is on the `Sdirk22` table;
    the W⁻¹ filter stays a driver solve.** The open part of task 4.1 was
    the driver's embedded SDIRK estimate and the Hosea–Shampine filter.
    The estimate is a stage-table property, so it moved:
    `Sdirk22::restart_gamma()` (the driver's own `1 − 1/√2`, kept apart
    from `Sdirk22::gamma()`'s literal as DECISIONS 4 requires),
    `Sdirk22::lte(h, γs, k1, k2)` (the state entries) and
    `Sdirk22::lte_q(Δψ5, Δ1, γs)` (the charge / flux rows), each the
    expression it replaced; γs is passed, not recomputed, so the driver
    evaluates it once as before. The filter is not a table value: it is
    two solves on the step's factor over a history copy with its state
    slots overwritten (already tagged `factor-reuse`, DECISIONS 22); it
    stays in `run_transient_trbdf2` with the other solves, and a policy
    that wants it (task 15.2's restart) calls it there. Task 4.1 is
    complete with that reading.

25. **Group 5: the policies that are a decision became types; the two
    that are a loop over the engine's state did not.**
    `solver/step/policies.hpp`: `HalvingLadder` (`cap` = min(requested,
    20), `n_sub` = 2^h, `sub_dt` = dt / 2^h), `GuardPolicy::apply` (the
    freeze then the clamp, returning the current and the two flags the
    record counts) and `RestartPolicy` (the fixed engine's three SDIRK
    steps and its γ literal; `None` is `restart_rule` off, a run-time
    option, so no type). Each is the expression it replaced; the driver
    keeps the loops that apply them (rollback, sub-steps, the
    `dt_retries` / `inductor_guard_actions` records). `ShrinkAndRepeat`
    is `LteController::reject_factor` (controllers.hpp, task 5.1): no
    second name. Left open: `IterateAtStepEnd` (the event iteration:
    solves, mode settle, split events and lines interleaved, already the
    `run_event_iteration` lambda) and `Localize` (the TR-BDF2 probe /
    landing phases). As free functions they need the engine's whole
    state as arguments, and the group-2 lambda showed the fixed engine
    cannot afford a closure on its step path (DECISIONS 22a); they move
    with the decisions in groups 14–15. Oracle for 5.3: a new dump
    (`poldump_plugin.py` over the 11 test files that produce the three
    records: 606 results, 4 with `dt_retries`, 4 with
    `inductor_guard_actions`, 29 with `event_iteration_breaches`) compared
    byte for byte against `485337aa`, which is itself byte-identical to
    the 400011ee baseline on every other suite.

26. **Tasks 6.2 / 6.5: the equality proof is the stored-baseline identity,
    run locally; no runner job.** The legacy TR-BDF2 loop is deleted
    (DECISIONS 20, task 13.1) and there is no public `trbdf2-legacy` name
    (DECISIONS 17), so "`trbdf2-next` equal to `trbdf2`" and "the matrix
    equal for `trbdf2` and `trbdf2-legacy`" can only be the comparison with
    a baseline recorded at the branch point:
    `benchmarks/tools/trbdf2_identity.py compare` (380/380 at every group
    of this change, `grp_*.txt`) and `pwl_identity.py` (399/399). It is
    not added to CI. The hashes are SHA-256 of result bytes, which depend
    on the compiler, libm and Eigen version (CI builds GCC 13, Clang +
    libc++, MSVC and Eigen 3.4.0; the baseline is macOS clang with Eigen
    5), so a stored hash set would be one platform's and would need a
    re-record on every toolchain bump. The repository has no small subset
    of stored result hashes to reuse: its committed goldens
    (`benchmarks/tools/goldens.py`, in CI) hash only the integer switch
    record and compare states to a tolerance, by design ("a bit-exact
    hash of floating-point output is never the key"). What CI does check is the counter
    gate (`benchmarks/manifests/perf_counters.yaml`, 1.02x on trbdf2) and
    the golden suites. The gate stays local and four-part (DECISIONS 2).
    Cost is instructions per accepted step (DECISIONS 16 / 18 / 20), not
    ns/step. Both boxes stay open: the runner job is not built, by this
    decision.

27. **Task 6.3: a Newton-retried TR-BDF2 step allocates, about 10–16
    operator news each; measured, not fixed.** The hidden case could not
    reach the retry path: with a short Newton budget the gated IGBT
    chopper either aborts at h_min at t = 0 or never retries, and a
    resistive edge into a Shockley diode fails at every h. A 100 V pulse
    into an inductor-fed Shockley diode (L = 10 µH, RC load) retries all
    along, because the end-of-step current grows with h. Operator-new
    counts per run (1/4 span -> full span):
    | Newton budget | accepted | rejected | retries | news |
    |---|---|---|---|---|
    | 50 (default) | 3,158 -> 11,626 | 331 -> 1,256 | 0 | 117 -> 125 |
    | 20 | 3,172 -> 11,676 | 331 -> 1,310 | 46 -> 245 | 604 -> 2,615 |
    | 12 | 3,233 -> 11,969 | 444 -> 1,800 | 81 -> 348 | 1,397 -> 5,618 |
    | 8 | 3,255 -> 12,065 | 474 -> 1,897 | 109 -> 491 | 1,607 -> 7,038 |
    Accepted and rejected steps are O(1). The retry path is not: about 10
    news per retry at budget 20 and 16 at budget 12, with no retry left at
    the default budget. The source is the failure report. `pwl::
    solve_with_newton_in_place` signals a failed solve by throwing a
    `std::runtime_error` whose `std::format` message (row labels included)
    is built on every failure, and `run_transient_trbdf2` catches it and
    copies `what()` into `newton_last_error`, a message used only if the
    run later aborts at h_min. A fix is byte-identical on results: a
    non-throwing failure status, with the message formatted only at the
    abort. It is not done in this slice. The solver has seven throw sites
    shared with the fixed engine and the DC path, the abort message text
    must stay identical, and the change sits on the fixed engine's step
    path, which is under the cost gate. It belongs with the solve-point
    work of groups 14–15. The test is un-hidden as two sections: O(1) over
    accepted and rejected steps (default budget), and a per-retry bound
    (≤ 24 news per retry) as a regression guard. 6.3 stays open.

28. **Task 12.2: bit-identical split resume where the snapshot is the
    whole loop state; the switched case waits for the loop, not for a
    format change.** Added in `test_trbdf2_resume_controller.py`: an RLC
    split at two step times resumes bit-identically, with times and states
    `array_equal`. A snapshot whose controller slot is cleared (pickle slot
    14 -> `None`) resumes to tolerance. A `pwl` snapshot (no controller
    block) resumes on `trbdf2`, and the reverse, to tolerance (measured
    1.4e-7 and 1.3e-7 absolute on the final state). A bit-identical buck
    split (0/44, DECISIONS 12) needs the loop's gate-learning and hold
    state in the snapshot, which would change what a snapshot contains and
    its pickle layout. By this slice's rule that is not done here: it
    comes when the skeleton owns that state (groups 14–15) together with
    the device-interface pickle (DECISIONS 12). 12.2 stays open on that
    part. 12.3: the snapshot section is in `docs/result-reference.md`.

29. **Task 14.1, slice S1 (2026-11-29): the outer loop exists and drives
    TR-BDF2; ticks and monitors are its instant. Two amendments to D8.**
    `solver/step/outer_loop.hpp`: `step::run_segments<I>(ctrl, body,
    at_instant, arm)` runs the D4 step loop (`step_once`) as segments: it
    arms the instant, runs attempts until one ends with `at_instant()`
    true, and arms again. `run_transient_trbdf2` (both integrators) calls
    it instead of `step::run`; `tb_begin` runs `fire_due_ticks()` and
    `fire_due_monitors()` only when armed, at the program point they ran
    before. `at_instant` is `t >= queue.next_of_any(ControlTick | Monitor)
    − h_min` (`EventQueue::next_of_any`, one scan): every attempt start
    at which either handler's own guard can fire satisfies it (the
    guards stay), and nothing between an attempt's end and the next
    begin moves `t` or the queue (`done`, `poll`, the hook copy, the
    attempt count, the grind refusal), so the handlers run at the same
    attempts with the same state — no number changes by construction.
    The calls inside `tb_commit` at a landed edge / breakpoint are
    unchanged. Gate edges, source breakpoints, the step-boundary settle
    and the diode landing are still processed inside the landing attempt
    (the next slices: breakpoints, then gate edges with the settle); pwl,
    then its event split, and the exact engine
    are not on `run_segments`. Hence 14.1 stays open.
    Amendments to D8, recorded rather than built:
    (a) The instant runs inside the next attempt's `begin`, not before
    the step: run before `poll` it would reorder the controller against
    `should_continue` (a Python callable) and the grind refusal. The
    outer loop arms; the body runs.
    (b) Under the legacy policies a kind that does not land (`Monitor`;
    output samples on an engine without an output grid, i.e. TR-BDF2,
    which records every step) is taken at the first attempt start at or
    after its instant, not returned at by `seg.advance`: making it a
    landing changes the step sequence, which 14.2 forbids. D8's
    "returns at e.t" holds for landing kinds only.
    Two obstacles to D8 as written, for S3 / S5: an opaque gate's edge
    is located by sampling inside `tb_clamp` (`gate.locate`, then
    `queue.locate`), so it is a `watch` event found during the segment,
    not `queue.peek()`; and `tb_clamp`'s landing rule is per kind (the
    `h_min/2` slack on the first landing only, the no-final-sliver drop
    within `64 h_min` of `t_end`, line kinks that are not queue events),
    so `next_landing()` cannot replace it — the segment end stays
    `tb_clamp`'s decision in the legacy policy.

30. **Task 14.1, slice S4 (2026-11-29): pwl's control ticks are the outer
    loop's instant; slice S2 (TR-BDF2 breakpoint restart) is stopped.**
    S4: `run_transient` (fixed engine, dynamic and static paths) runs its
    phases by `step::run_segments` when the run has ticks, and by the
    unchanged `step::run` driver otherwise (a second out-of-line driver,
    `run_twin_ticks`, so a run without ticks pays nothing per step). The
    tick observer takes `tick_queue.take_due` only when armed;
    `at_instant` is `fixed_grid.at(k_off + clock.k) >= next_of(ControlTick)
    − tick_tol`, i.e. `take_due`'s own test at the next begin's `t` (the
    queue holds only tick sources, `x − tol` is monotone, nothing between
    two begins touches the queue), so the ticks are taken at the same
    steps with the same arguments. `ticks->before` and the caller's
    observer still run every step. The priming calls (`t_start`, the
    static path's step 0) run armed, as before. pwl never cuts a step
    (`IndexPhaseBody::after_solve` is always true), so a segment ends on
    grid points only.
    S2 stopped, not identity-preserving. The breakpoint restart
    (`trbdf2_transient.hpp` `tb_commit`, the `landed_on_bp &&
    !landed_on_edge` branch, `fire_due_ticks` + `gate.learn_period` +
    `restart_after_gate_event(false, …, /*commit=*/true)`) runs before
    `on_step` and before the next attempt's `done` / `poll`. Its committed
    probe path writes `t = t_plus`, `x = x_trial`, `x_mask = m_probe`,
    pushes a row and calls `hooks->accepted` / `device_state_once`
    (`restart_after_gate_event`, the `lin && … && commit` branch,
    ~`:2128-2153`); `tw_on_step` then passes that `t`, `x`, `x_mask` to
    `hooks->step` (~`:5121-5131`). Moved to the next begin, (1) the step
    hook sees the pre-restart end state and the probe's step is not
    fused into it, (2) `should_continue` (`tb_poll`) runs before the
    restart, so a run cancelled there loses the probe row (the
    committed-probe path) or the post-edge slots and their snapshot
    marker `slots_only_t` (the sample path), (3) the restart's
    `hooks->accepted` and `device_state_once` move after
    `should_continue`, and (4) a landing that is the run's last attempt
    ends the run (`done`) before any later begin, so its restart would
    not run at all. Deferring `on_step` with it reorders the user's
    `on_step` functions against `poll` too.
    The restart stays in the landing commit until the hooks are
    instant events themselves (D8's `process_instant` with `on_step`
    after it), which needs the probes' hook contract changed first —
    not a 14.x identity slice.

31. **Task 14.1 (proposed 2026-11-29, not built): a landing's instant is
    processed by the outer loop at the END of the landing attempt,
    between `commit` and `on_step`; no hook changes.** S2 stopped
    (entry 30) because it moved the breakpoint restart to the NEXT
    attempt's `begin`, past `on_step`, `done` and `poll`. The restart
    does not have to move that far to belong to the outer loop. Today
    an accepted attempt runs `commit -> on_step -> ctrl.accepted ->
    ctrl.advance`, and the landing work is the tail of `tb_commit`
    (`trbdf2_transient.hpp` ~4977-5085: the `landed_on_edge` branch
    with `fire_due_ticks`, `gate.learn_period`, the edge settle and
    `restart_after_gate_event(…, commit)`; the `landed_on_bp &&
    !landed_on_edge` branch; the post-edge memory `h_mem_gate`; then
    `if (sdirk) diode_slot = -1`). Nothing in `tb_commit` runs after
    that tail.
    Design. (a) `step_once` is cut in two at that point:
    `step_attempt` (done … commit, returns the frame and the status)
    and `step_finish` (`on_step`, `ctrl.accepted`, `ctrl.advance`);
    `step_once` = the two, so `step::run` and every non-segment
    caller are unchanged. (b) `run_segments` takes two instant slots:
    `end_instant`, called after `step_attempt` when the body reports a
    landing (`landed()`: the flags the tail reads today,
    `landed_on_edge || landed_on_bp || pending_gate_slot >= 0`, or
    always-true with the branches' own guards kept), and the armed
    `begin` slot of entry 29 (ticks, monitors, and the step-boundary
    settle `:3268-3294`, which runs after `poll` today and stays
    there). (c) The tail moves verbatim into `tb_instant`, the
    `end_instant` handler; `tb_commit` ends where the tail began.
    Identity. The same code runs at the same program point: between
    the last statement of `commit` and `on_step` nothing else runs, so
    every hook call keeps its arguments and order — `hooks->accepted`
    and `device_state_once` of a committed probe (`:2147-2153`), the
    probe row, then `tw_on_step`'s `device_state_once` and
    `hooks->step(t_start, …, t, x, x_mask)` spanning the probe (fused,
    as today), then the next attempt's `done` / `poll`
    (`should_continue`). A cancel lands exactly where it lands today;
    a run whose last attempt lands still runs the restart (it runs
    before `done` is asked).
    Hook consumers and what they observe (unchanged in every case):
    the loop feed's step sink, `on_event`, `on_sample`
    (`record/loop_feed.hpp:239-246`); the loss port's `on_event` /
    `on_accept` (`dsed/loss_port.hpp:143, 159`); the recorder's
    `on_accept` (`record/recorder.hpp:933`); the output trace's
    `on_device_state` (`xdev/output_trace.hpp:38`); the dsed adapter
    (`dsed/loop_feed_adapter.hpp:79, 103`, exact engine only). No
    production code registers `on_step` functions; the stepper tests
    do (`core/tests/step/test_stepper.cpp:139, 367`) and their logged
    phase order gains no entry when the body has no `end_instant`.
    What stays inside the attempt, by necessity: a diode crossing
    LOCATED inside the step (`tb_after` ~4300-4320,
    `record_post_event` + `restart_size_after_diode_event`) runs
    before `commit`'s row and `hooks->accepted`; moving it after the
    commit reorders it against them. It is D8's `watch` event; it
    joins the end slot only when `Localize` keeps only the location
    (D8's step-7 change), which moves rows — a 14.2 sequence oracle,
    not an identity slice. The commit's own diode landing
    (`net_flip`, ~4818-4824) is in the middle of `commit`, before the
    row: same.
    What D8 as written would still change, and therefore belongs to
    the number-changing release (group 17), not to 14.1's legacy
    policy: one `process_instant` with the ticks first and the
    restart's probe as the next segment's own step. That calls the
    tick handlers before `should_continue` instead of after it at a
    non-landing instant, and splits the fused `hooks->step` into two
    calls (the landing step and the probe step).
    Effect on the plan. S2 and S3's restart half become one slice
    ("end slot", S): a driver cut and a verbatim move, gated by the
    trbdf2 identity set. It gives `ModeSelector` / `ReinitService`
    (15.1, event-queue 11.1) one named call site per instant on
    TR-BDF2. The pwl twin is the split's last piece and waits for S5,
    which no waiting task needs (`.scratch/s14c/UNBLOCK.md` on the
    branch that wrote this entry).

32. **Task 14.1, slice S7 (2026-11-29): the fixed engine's decimated rows
    come from the queue.** `run_transient` (V1 overload, dynamic and
    static paths) registers one `OutputSample` periodic source of period
    `store_every · dt` on its own queue, started at the run's first grid
    point, when `store_every > 1`; each record takes it (`take_due`, tolerance
    `dt/2`: the instants are grid points, so the take answers at the same
    steps as `k % store_every == 0` whatever the round-off of `j·(m·dt)`).
    The dynamic path's IC row takes sample 0. A run that stores every step
    registers nothing and tests one bool where it computed a modulo. The
    V0 overload (no history, the cache-only entry point) keeps its modulo.
    No number moves: pwl 399/399 and TR-BDF2 380/380 identical, 585
    YAMLs, every `simulate()` of the test files that use `store_every`
    (the long-stress file aside) identical (1238/1238 calls); LTO cost on `buck_pwl` / `vsi_pwl` within
    the instrument's repeat spread (`.scratch/s14c/fin_summary.txt`).

33. **Task 14.1: what the tasks listed as waiting on it really need
    (2026-11-29, the owner's delegate, close-out pass 2026-11-29; from the audit `p5-machines/.scratch/s14c/UNBLOCK.md`).**
    Of the sixteen tasks listed as waiting on 14.1 only two depend on
    it: event-queue 10.1 (done by slice S7, entry 32) and exact 9.1,
    which needs a `Segment` concept (`advance(x, t, t_next, watch) ->
    t_hit`) and the exact scheduler loop (`dsed/scheduler.hpp`, already
    D8-shaped) driven by `run_segments` as a segment (S6; blocked by
    the ownership of `dsed/scheduler*.hpp`, not by this change). Exact
    14.x and D11's per-segment `auto` (16.1) also need it, but are gated
    first by exact 11.x. Every other listed task is gated by its own
    track and would not move if 14.1 were finished: device-interface
    9.x (LOOP FREEZE; `StepHooks::on_device_state` exists), 11.x and
    14.x (stamping; a group-name clash), exact 9.2 / 9.3, stepper 15.x
    and event-queue 11.x (complementarity group 6, branch-form group 5),
    sensitivities 4.4 and PSS 6.2 (stage-level recurrence inside the
    step), pwl-igbt 4.3 (`dsed/scheduler.hpp` ownership), event-queue
    10.2 (an exact output grid in the dsed files). Decision: the slices
    S2 and S3 as planned (moving the gate-edge / breakpoint restart and
    the boundary settle to the next `begin`) and S5a–d (pwl's split as
    segment ends) serve no waiting task and are not scheduled. What
    remains of 14.1: (1) the end-of-landing instant slot of entry 31,
    which gives stepper 15.1 / event-queue 11.1 their one call site;
    (2) the `Segment` concept with the exact loop under `run_segments`
    (S6); (3) TR-BDF2 as an advanceable segment, for the exact hybrid.
    The task's "partial:" note says so; the notes of exact 9.x / 14.1,
    sensitivities 4.4 and PSS 6.2 were corrected to match.
    (`add-unified-device-interface` was not edited in this pass.)

34. **Tasks 6.2 / 6.5 closed as superseded (2026-11-29, the owner's delegate, close-out pass 2026-11-29).** Entry 26
    kept both boxes open only because the runner job was not built. The
    runner job is struck: the equality proof is the stored-baseline
    identity (`trbdf2_identity.py` 380/380, `pwl_identity.py` 399/399),
    run locally, and CI keeps the counter gate and the golden suites.

35. **Task 14.1 (1) built (2026-11-30): the end-of-landing instant slot of
    entry 31, on TR-BDF2 (both integrators).** `solver/step/stepper.hpp`:
    the deciding branch of `step_once` is `step_attempt` (done … commit,
    `Accepted` = commit ran) then `step_finish` (`on_step`, `advance`);
    `step_once` is the two, so `step::run` and every other caller are
    unchanged. `solver/step/outer_loop.hpp`: a `run_segments` overload
    with a fifth argument `end_instant`, called after every accepted
    attempt's `step_attempt` and before its `step_finish` (deciding bodies
    only, `static_assert`); the four-argument overload (pwl with ticks)
    is untouched. `trbdf2_transient.hpp`: the tail of `tb_commit` (the
    post-edge memory `h_mem_gate`, the gate edge's tick / `learn_period`
    / settle / `mode_site` / committed restart, the next proposal
    `h *= fac` and the diode memory, the source breakpoint's restart,
    `diode_slot = -1`) moved verbatim into `tb_instant`, guarded by the
    same `!commutated` it sat under; `landed()` of entry 31 is the
    always-true form, the branches keep their own guards. Nothing runs
    between the end of `commit` and `on_step` but the slot, so every hook
    keeps its arguments and order. pwl's twin still waits for S5 (entry
    31). What stays inside the attempt is unchanged: a diode crossing
    located in `tb_after` and the diode landing `tb_after` commits
    (entry 31, "by necessity"). Test: `core/tests/step/test_stepper.cpp` "the
    end-of-landing slot runs between commit and on_step". Identity vs an
    LTO base built from 623c7634's own tree: pwl 388/388, TR-BDF2 380/380
    (modes default / lcp / shadow), exact 36/36 on both profiles, rows
    8/8, exact call dumps 513/513, every `simulate()` of nine TR-BDF2
    hook / tick / loss / snapshot test files 321/323 (the two are a
    threaded `sweep`'s call order: the base differs from itself there).
    Cost (instructions per accepted step, LTO, 11 rounds, tip built in
    the base's directory layout; a tip built in the worktree showed
    +0.11 % on buck_pwl from the paths alone): buck_pwl −0.010 % (control
    +0.007 %, range −0.026 … +0.033 %); buck_trbdf2 +0.092 % (range
    +0.063 … +0.154 %; control +0.016 %, range −0.023 … +0.088 %): above
    the control's spread by about 9 instructions per step, not yet
    explained (the slot re-tests `commutated`; the frame is now
    default-built then assigned). Open: find and remove that cost
    before landing. (Entry 40: 7–8 of the 11 were the frame, removed;
    3–6 remain, not located.)

36. **Tasks 15.1 / 15.2 / 15.3 and event-queue 11.1 / 11.2 after the end
    slot (2026-11-30): not identity slices; not built.** Confirmed by
    reading the code at 623c7634 + entry 35:
    (a) TR-BDF2 runs a selection (an `events::settle` cascade, then
    `mode_site`, the `pwl::select_site` hook) at five sites: the initial
    settle, the step-boundary gate edge in `tb_begin`, the diode event
    located in `tb_after`, the diode landing in `tb_after`, and the gate
    edge landing (now in `tb_instant`). The source breakpoint restart
    runs no selection. Only the last is in the end slot; the two diode
    sites run before the commit's row and `hooks->accepted` (entry 31),
    so moving them to the slot moves rows. The step-boundary and
    gate-landing sites are one code shape (cascade on `mask_at(t_gates)`,
    `mode_site`, `restart_after_gate_event`) with different `t_gates`,
    probe step, message and `commit` flag; the initial and diode sites
    are not (the initial site stops on a failed probe instead of
    throwing; the diode sites probe on `mask_at(t)`).
    (b) "Once per instant on every strategy" needs the pwl twin of the
    slot (S5, not scheduled, entry 33) and the exact engine's scheduler
    (`dsed/*`, another line's files).
    (c) A gate edge and a diode crossing at one instant can be decided
    twice on TR-BDF2 today (the landing cascade under `mask_at(t)`, then,
    if the gates at the next begin still differ from `gates_decided`,
    the step-boundary cascade). Whether the boost of event-queue 11.2
    takes that path was not run. One selection there changes the
    probe's mask and the rows: a number change.
    (d) 15.2 renames the fixed engine's `RestartPolicy` into
    `Sdirk22x3` and makes CDA a policy: that is the restart-rule code of
    `run_transient.hpp`, owned by another line; at the flip it changes
    numbers.
    Options for 15.1: (A) a TR-BDF2-local `gate_instant` lambda shared
    by the step-boundary and gate-landing sites — identity-preserving,
    but three other copies stay (initial, two diode sites) and pwl /
    exact keep theirs, so it is not "the single place"; (B) one service
    for all five TR-BDF2 sites plus pwl's event iteration and the exact
    scheduler, deciding once per instant — moves rows (c), so it belongs
    behind an option or at the flip (group 17), with the 15.3 /
    event-queue 11.2 tests as its oracle. Recommendation: (B), designed
    with the owners of `dsed/*` and the restart rule, built as an
    opt-in number-changing slice; (A) is not built because it adds a
    name without removing the copies that can drift. Not measured: no
    code was written for either.

37. **Owner's decisions on the open boxes (the owner, 2026-11-30).**
    - **0.1 not doing.** A precondition ("merged first"). Every slice ran
      on the integration tree against a recorded base instead (entries 2
      and 21); waiting for the other changes to merge would prove nothing
      the identity gates did not.
    - **8.5 remainder not doing.** `docs/mental-model.md` and the AI
      guide's engine section: the refactor changed nothing a user sees.
      `docs/solvers.md` ("For developers: where the stepper lives") and the
      CHANGELOG entry stay the record (task 6.6).
    - **11.3 not doing.** Its "four recorded-only fields" are named neither
      in the proposal nor in the design, and its line reference
      (`__init__.py:2391-2415`) is stale; the task cannot be checked as
      written.

38. **Task 15.1 / event-queue 11.1, the selection service on TR-BDF2
    (2026-11-30): measured, built as an opt-in, refuted by its own tests,
    not landed.** Sites (15496086, `solver/trbdf2_transient.hpp`): the
    initial settle (`mode_site` call after the cascade at `opts.t_start`),
    the step-boundary gate edge in `tb_begin` (`mask_at(t + h_min/2)`), the
    diode event of the chatter-safe path in `tb_after` (`mask_at(t)`, up to
    three times per instant: `chatter_n <= 3`), the diode landing in
    `tb_after` (`mask_at(t)`) and the gate-edge landing in `tb_instant`
    (`mask_at(t + h_probe)`); each is an `events::settle` cascade then
    `mode_site` (which, under 'lcp', poses the LCP unless the cascade's mode
    is quiet). Exclusive by construction: the diode landing and the gate
    landing (`!commutated`), the gate landing and the boundary site (the
    landing sets `gates_decided`). Can meet at one t: a diode landing or
    diode event, then the boundary site (the landing resets
    `gates_decided` to `mask_step`); any site, then a diode event at the
    start of the next attempt (same t). Measured with a temporary trace
    (every `mode_site` call: t, gates, bits before / after; patch not
    kept) on the boundary-conduction boost (12 V, 100 µH, D = 0.5,
    10 µs; output a source at 23.999399535051662 V, bisected on the exact
    engine so the diode's turn-off is on the gate's turn-on at T; the
    exact engine: turn-off at 1e-5 exactly), the 6.2 list and the
    bridges of `test_mode_trbdf2.py`:
    - default: the boost's coincident instant T runs two cascades (diode
      landing, then step-boundary), both "diode OFF", in agreement with the
      exact engine; at 2T the gate landing decides it alone (one cascade).
      Single-phase floating bridges: 19 instants each with three diode-event
      cascades, all agreeing (no flip). Other cells: one cascade per instant.
    - 'lcp': boost 50 Ω and 500 Ω at t = 0: the initial LCP says D1 OFF,
      then a diode event at the same t poses a second LCP that says ON
      (180 / 359 commutations against the default's 179 / 358);
      `bridge1_vf07` at 0.1537 s: diode landing 0000, then a diode event
      at the same t 0110. Two selections at one instant that disagree.
    - The coincident boost under both forms matches the exact engine:
      measured, peak currents within 3.7e-13 A of 0.6 A over 40 periods;
      the test below asserts only the derived bound (14-16 steps per
      half period x (atol + rtol 0.6 A), >= 8.4e-5 A), the exact engine's
      turn-off within 1e-15 s of T, and lcps <= 2 per period (a total,
      not per instant). The per-instant counts above are from the trace,
      not asserted. Vout: 60 halvings of [23.99, 24.0] V on the exact
      engine's first turn-off instant.
    Built (patch `.scratch/sel/once_per_instant_lcp.patch` of the p4
    worktree, not committed): under 'lcp' a site at the t and mask of the
    instant's last selection keeps it (as a quiet site, counted in
    `cached_sites`), and the diode sites select under the instant's gates
    `mask_at(t + h_min/2)`. It removed every two-LCP instant of the survey
    and gave the boost the default's 179 / 358 commutations, but five
    'lcp' tests failed: the chatter guard gave up (`mask_cycles` 1 on
    boost 50 / 500) and both single-phase bridges and the hysteresis
    rectifier failed `_one_lcp`. Mechanism: the second selection at a t is
    not a duplicate. The first is posed at the tie the instant presents
    (v_D = 0, i_D = 0: zero IC at t = 0; a bridge leg at its zero
    crossing), where the position-level LCP has more than one solution and
    picks one; the next step's crossing test then reads the trajectory's
    direction and finds the picked mode on its forbidden side at t. Keeping
    the first answer leaves the step to re-find the crossing until the
    chatter guard stops it. Deciding once needs the selection to read that
    direction itself (a derivative-level LCP at a degenerate pose, the
    lexicographic form), so that its answer is the one the step accepts.
    Nothing is landed in C++; the boost test
    (`test_coincident_gate_edge_and_diode_turn_off_agree_with_the_exact_engine`,
    default and 'lcp') is the oracle for that slice. What remains for 15.1 /
    11.1: on TR-BDF2 the derivative-level pose, then the instant record
    above; pwl's twin of the end slot (S5); the exact scheduler (`dsed/*`,
    another line); 15.2's re-initialisation service (restart-rule code of
    `run_transient.hpp`, another line). Not measured: whether the default's
    two cascades at one instant can disagree when the diode landing falls
    within h_min/2 before the edge (its cascade then reads the pre-edge
    gates); no circuit here put it there.

39. **Task 15.1 / event-queue 11.1 on TR-BDF2 under 'lcp': a tie is decided on
    the next step, a landing at the instant's resolution, then one selection
    per instant (2026-11-30).** Entry 38's two disagreeing instants were
    re-measured with the trace build first; they are two mechanisms, not one.
    (a) Boost 50 Ω at t = 0 is a tie: pass 0 of the selector (the femtosecond
    probe, 2e-17 s) reads v = i = 0 for D1, the complementarity spec's D5
    widenings re-solve the SAME (Z, u) (F2: every pass is the site's own
    system), so nothing new is seen and the remaining tie goes OFF; the next
    step (2e-10 s) then reads D1 forward-biased by the switch's drop and the
    diode-event path re-poses at t = 0 three times (OFF each time) until the
    chatter guard gives up (`ties` 4, `mask_cycles` 1 on a 2e-5 s run; over
    the test's 400 T the first step differs: `ties` 1, `mask_cycles` 0, 180 / 359
    commutations; base b4d2fe2a package). The exact engine
    conducts D1 from t = 0 (its first interval's mask has S and D1 ON).
    (b) `bridge1_vf07` at 0.153704041277 s is not a tie: the landing is
    2.2e-9 s short of the exact engine's turn-on (0.153704043488 s), its
    probe (2e-9 s) reads the gap positive beyond tol_w, so the LCP keeps 0000
    (Trivial); the next step finds the crossing less than dt_floor =
    max(h_min, 1e-4·h) = 2e-8 s after t, which the diode-event path carries
    as AT t, and its site, probed at dt_floor, reads 0110.
    Design (consistent with D5: "the larger step carries the next terms of
    the expansion"; F2 kept for pwl):
    1. Tie, derivative level. Under 'lcp' on TR-BDF2 the tie passes (100·h,
       1e4·h) are posed on the NEXT step itself — the site's mask, a trap step
       of h_site from the committed state, sources at t + h_site
       (`select_site(..., b_next)`) — with the decided ports fixed, the
       selector's own rule. At a tie (w ≈ 0, i ≈ 0) the gap and current at
       h_site are h·(dw/dt, di/dt) + O(h²): the LCP on the tied pairs over the
       step is the derivative-level LCP in the step's own difference form, and
       its answer is the mode whose end-of-step signals the crossing test
       accepts. Second level: the 1e4 pass re-reads that pose with the
       tighter current band (tol_w·C_max/h shrinks); the pose already carries
       every order of the step, so no separate second-derivative pose is
       built. Fallback: D5 unchanged (a remaining tie that pins an island is
       judged, other ties OFF). Not reachable on pwl or dsed: only TR-BDF2's
       'lcp' sites pass b_next (pwl's site step is its horizon, F2; dsed has
       its own widenings at h_e).
    2. Landing at the instant's resolution. Under 'lcp' the landing's site
       probe is max(h_zero, dt_floor), the step the diode-event site already
       uses: a crossing within dt_floor of t belongs to t on that path, so it
       does at the landing too. The probe is not committed (x_sig only). A
       first attempt re-probed every site at dt_floor; it moved the buck
       family by +2.9e-5 V (the gate-edge sites commit their probe), so only
       the landing changed.
    3. One selection per instant (`.scratch/sel/once_per_instant_lcp.patch`
       of entry 38): a site at the t and mask of the instant's last selection
       keeps it (counted `cached_sites`); the two diode sites select under the
       instant's gates `mask_at(t + h_min/2)`, as the step-boundary site.
    Measured (trace build, every `mode_site` call): with 1–3 all 19 tests of
    `test_mode_trbdf2.py` pass unchanged (entry 38's patch alone failed 5);
    1 alone (no instant record) passes all 19 and removes case (a); 1 + 3
    fails the two single-phase bridges (`mask_cycles` 2: case (b)). Survey (scratch script `.scratch/tie/survey.py` of the p4 worktree, not
    committed; 'lcp'):
    no instant with two selections in the BCM boost (one landing + one cached
    boundary site), the nine 6.2 cells, the boosts and the three bridges;
    boost 50 / 500 Ω 179 / 358 commutations = the default's = the exact
    engine's diode events; bridges: 39 / 40 / 120 commutations, 0 cached
    sites, 0 mask cycles; bridge1_vf07's turn-on at 0.1537 s decided once
    (0110) at 0.15370404174 s, the exact engine's at 0.15370404349 s (the
    0110 interval follows on both). Over 0.05-0.2 s every exact turn-on has
    an 'lcp' event within 1.4e-8 s (median 2.5e-9 s; asserted <= 2e-8 s, the
    instant's resolution at h = 2e-4 s); without change 2 the record of 3
    reads `cached_sites` 6 and `mask_cycles` 2 on bridge1_vf07, which the new
    bridge test catches. End values unchanged on the 6.2 cells
    and the three-phase bridge; single-phase bridges 95.171116357 V
    (default 95.171117105, trbdf2 rtol 1e-10 reference in `test_mode_pwl.py`)
    and 93.838055084 V (default 93.838055808): within the default's error,
    asserted by `test_lcp_bridges_on_trbdf2`. Default and 'shadow' paths:
    unchanged by construction (every new branch tests `mode_selection == 2`;
    `h_zero` takes a 0 floor otherwise). Not measured: whether a tie that
    stays inside tol_w over the whole next step can still be seen by the
    step's crossing test (its band `held_tolerance` is the diode's, not the
    selector's); no survey circuit has one. Open risk (reviewer): the tie
    pose has no horizon cap (`select_site` passes +inf), so a DECIDED port that
    really crosses inside the next step reads as a contradiction and is freed
    (complementarity DECISIONS #24, now at h instead of 1e4·h); `unfixed` is 0
    on every survey circuit, no counterexample built.
    Gates on 2d540697 (base b4d2fe2a, its own LTO build): pwl 388/388 identical;
    exact 36/36 (default, shadow), rows 8/8, exact calls 515/515; trbdf2 346/380,
    the 34 that moved are all 'lcp' (default and 'shadow' identical): 27 only
    factor-cache counters, 7 with commutation counts or states — back_to_back
    6 -> 5, boost_classic / erickson boost 43 -> 42, interleaved boost 93 -> 92
    (each = the default's), psfb 33 -> 32 (default 31), end states <= 4.1e-8
    relative (cascaded boost-buck, sepic, the boosts). The default is the oracle
    for these seven (the exact engine only for the 6.2 boosts and the bridges).
    Cost (LTO both sides, tip in the base's layout, 11 rounds): buck_pwl +0.003 %
    (control -0.013 %), buck_trbdf2 -0.008 % (control -0.018 %).
    What remains for 15.1 / 11.1: pwl's twin (the end slot S5, entry 33), the
    exact scheduler (`dsed/*`, another line), 15.2's re-initialisation
    service, and the default path (still two agreeing cascades at the BCM
    boost's instant and three at each single-phase bridge turn-off).
40. **The end-of-landing slot's cost, and the 'lcp' tie pose next to a decided
    crossing (2026-11-30).**
    (a) Cost of entry 35. Variant packages, each an LTO build of a git
    archive in the base's layout, measured in one interleaved run (15
    rounds; base 72ebffed, the tree before the slot's merge; control a byte
    copy of it): the head 6d343900 read +11 instructions per accepted step
    on buck_trbdf2 (+0.100 %) and +12 on bridge_trbdf2; the head with the
    slot's diff reverse-applied read +0.0 (so the later merges cost
    nothing and the +11 was the slot). Most of it (7–8 of 11) was the
    slot's frame:
    `step_once` declared `StepFrame f;` (zero-built) and `step_attempt`
    assigned it through a reference, where it had been built once from
    `ctrl.frame()`. Fixed by giving `step_once` the slot as a parameter
    (`end_instant`, default `NoInstant`, called between `commit` and
    `on_step`) and deleting `step_attempt` / `step_finish`; the five-argument
    `run_segments` calls it. Four interleaved runs of this form against the
    same base: buck_trbdf2 +0.031 / +0.041 / +0.030 / +0.028 % (+3 to +4.5
    instructions; control medians −0.016 … +0.005 %, control ranges up to
    +0.032 %), bridge_trbdf2 +0.004 … +0.058 % (control ranges ±0.15 %:
    noise), buck_pwl / vsi_pwl ±0.01 %. Two other suspects measured and
    refuted: the second `commutated` test (a `commit` that returns whether
    it committed, so the slot shares its test: +4.3, no better), a separate
    closure for the slot (the slot as the commit closure's second
    instantiation: +3.8, no better); a `Verdict::Landed` that skips commit
    and slot was worse (+7.2, bridge +15). A residual of 3–6 instructions
    remains (+0.03 … +0.055 % over five runs, one-signed, at or above the
    control's maximum: real, not noise); it is not located, and every form
    that keeps the slot a separate call site after `commit` reads it. The
    gate run against the integration head 6d343900 (11 rounds): buck_trbdf2
    −0.048 % (control −0.003 %), bridge_trbdf2 −0.106 % (control −0.011 %),
    buck_pwl +0.020 % (control +0.007 %), vsi_pwl +0.054 % (control
    +0.067 %).
    (b) The open risk of entry 39 (reviewer of 2d540697): the tie passes
    pose the next step with the decided ports fixed and no horizon cap, so a
    decided port that really crosses inside that step reads as a
    contradiction and is freed. Smallest circuit
    (`test_lcp_tie_next_to_a_decided_crossing_keeps_the_exact_engines_instant`):
    D_A behind a sine from 0 (v = i = 0 at t = 0: a tie, forward over the
    step) and D_B decided at t = 0 with its own crossing at tau = 5e-9 s,
    inside the first step (2e-8 s); both polarities (D_B ON turning off,
    OFF turning on). It happens: `unfixed` 1 and the LCP's answer turns D_B
    early. It does not reach the run: `mode_site` (trbdf2_transient.hpp,
    after `pose()`) restores the selected bits, re-probes the site at
    dt_site and judges them with `judge_resolved`; D_B early violates its own
    probe by its full pre-crossing current (ON → OFF: the gap at the probe
    is that current through the port's driving-point resistance) or gap (OFF
    → ON: a reverse current), so the selection is counted `inconsistent`
    and `settle_by_sign` re-decides from it. The judge can pass an early D_B
    only when that violation is inside its tolerance tol·vscale (volts, the
    whole circuit's scale), the band in which the selector itself calls a
    port a tie; that band is not a time resolution (reviewer: the same
    circuit with VA = 1000 V, VB = 1 V, tau = 2e-9 s keeps D_B OFF from
    t = 0 under 'lcp' with `unfixed` 0, through the site's own pass, not the
    tie pose: D_B's 6e-8 A is a tie at that scale; the missed charge is
    ~1e-16 C). Measured on the test circuit: D_B's event at the exact engine's instant
    (turn-off 0 s, turn-on 8.4e-13 s away; asserted ≤ 4e-12 s, two
    resolutions of the 2e-8 s step; an early decision would be 5e-9 s off),
    identical to the default's events. Cost of the guard path: that
    instant's tie is then settled by sign at the probe, not at the
    derivative level of entry 39 (D_A by its probe sign here; a boost-at-zero
    tie next to a decided crossing would fall back to entry 39's case (a)),
    counted in `inconsistent`. No horizon cap added: a cap would need the
    decided ports' crossing times inside the pose, which is what the step's
    crossing test computes after the selection.

41. **Task 6.3: a failed Newton solve is a status on TR-BDF2; the message is
    built only when a run aborts on it (2026-12-01).**
    Present state (read, then measured on a4275e09). `pwl::
    solve_with_newton_in_place` threw a `std::runtime_error` from seven
    sites (plus `NewtonRoundoffBudgetExceeded`, a run budget, unchanged): three of plain Newton (non-finite state, non-finite residual,
    budget exhausted), which become the status, and four that stay
    throws (the three Levenberg-Marquardt ones and "structurally
    singular": an LM attempt copies the Jacobian and builds a solver,
    and a structural failure needs the factor's diagnosis, so those
    paths allocate anyway; LM runs only when asked or after a singular
    factor). TR-BDF2's
    `solve_dispatch` caught every one and copied `what()` into
    `newton_last_error`, read only by five abort messages (h_min, probe,
    landing, ESDIRK). The budget-exhausted message formats two row labels
    and, under the round-off acceptance, a decline note: 10–16 operator
    news per failure (entry 27) plus the unwind. How often: at default
    options on the benchmark circuits that run Newton on TR-BDF2 (ll08,
    ll12–ll16, buck_mosfet_nonlinear, mosfet_nmos_dc) only ll08 fails,
    6 solves in 1,993 accepted steps; the 6.3 circuit at a Newton budget
    of 12 fails on 348 retries in 11,963 accepted steps, and the two
    benchmark circuits that abort at h_min (buck_igbt, ll11) fail at
    every retry down the ladder. The fixed engine's dt-retry ladder
    retried no step on any of these circuits at their netlist dt.
    Design. `pwl::NewtonFailure` holds what those messages name (kind,
    iteration or budget, both norms and rows, both scales, both
    tolerances, the decline note's fields) and `message(graph, pool)`
    formats it with the format strings moved verbatim. The solver takes
    an optional `NewtonFailure*` (last parameter, default null): given,
    a non-convergence or non-finite iterate is written there and the
    solver returns with the last iterate in `x` (what a throw left);
    null, it throws `std::runtime_error(f.message(...))` as before, so
    the fixed engine, the DC cascade and every other caller are
    unchanged. TR-BDF2 passes one and keeps the last failure as data
    (`NewtonLastError`: the failure, the linear-solve retry's failure,
    or the text of a failure that still throws), formatted at the abort
    as `first + "; retried from the linear solve: " + retry`, as before.
    Not done: the fixed engine still throws. Its Newton failures cross
    the restart-rule code (`run_event_iteration`, `restart_lined`,
    `split_step`, owned by another line tonight) to the dt-retry ladder,
    and every retried step stores the message in the result
    (`DtRetry::reason`), so a retry there needs the string anyway; the
    one-iteration Newton of `decide_edge_mode` (restart rule only) also
    still throws "not converged" per call.
    Results: identical (no arithmetic changed; the retry takes the same
    branch). Text: `test_newton_roundoff_acceptance.cpp` "A Newton
    failure reported as a status carries the thrown text" compares the
    status's message with the thrown `what()` for every kind and both
    decline notes; the abort texts of nine failing runs were compared
    byte for byte against the base package (below). Allocation:
    `test_zero_alloc.cpp`'s retried section now holds the default
    section's O(1) bound on operator new (Eigen's per-solve copy of the
    start vector in `solve_with_newton_b_extra` mallocs, as before, on
    every solve): 124 -> 135 news for 81 -> 348 retries
    (before: 1,397 -> 5,618).
    Abort texts: nine failing runs (buck_igbt and ll11 at h_min on
    TR-BDF2, buck_igbt and the 6.3 circuit through the fixed engine's
    halving ladder, the snubbed flyback at a Newton budget of 2 on both
    engines and of 5 on TR-BDF2 (the probe-cascade abort), the 6.3
    circuit at budgets 2 and 3) print the same exception type and text,
    byte for byte, on the base and tip packages; nine carry the
    round-off decline note. Not covered by a run: the "retried from the
    linear solve" composition (covered by reading: same concatenation).
    Cost (LTO packages of a git archive in the base's layout, 7
    interleaved rounds, base a4275e09, control a byte copy; instructions
    per accepted step): buck_pwl -0.017 % (control -0.003 %), vsi_pwl
    -0.004 % (-0.002 %), buck_trbdf2 +0.068 % (-0.007 %), bridge_trbdf2
    +0.079 % (-0.041 %), ll08_trbdf2 -0.314 % (-0.002 %), the 6.3 circuit
    at budget 12 -16.24 % (+0.001 %): about 330k instructions saved per
    failed solve there. The first form (the record and its two saved
    copies in the engine's frames) read +0.27 / +0.32 % on the two linear
    TR-BDF2 cases; moving the three records to one heap block per run
    and copying a saved one only when a failure is set brought it to
    +0.07 / +0.08 % (+0.075 / +0.12 % against this run's control, 8–15
    instructions per step). That is NOT inside the control's spread: like
    entry 40's +9, it is open, to find and remove before landing (byte-
    identical packages were measured up to ~0.05 % apart on these cases).
