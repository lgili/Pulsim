# Decisions taken while implementing (owner decisions delegated)

1. **The one declaration is a C++ table.** `sim::kRunOptionTable`
   (`core/include/pulsim/sim/options.hpp`) has one row per `simulate()`
   keyword (plus the `c_blocks` circuit feature the router reads): the
   engines that honour it, which value means "not requested", its
   documented default and the mechanism the other engines lack. Python
   reads it (`pulsim._pulsim.run_option_table()`, `_run_options.py`); the
   dsed refusal, the post-routing refusal, the fixed-only blockers of
   `_trbdf2_blockers` and `pulsim.option_capabilities()` are all derived
   from it. A test asserts its names equal `simulate()`'s parameters, so a
   new keyword cannot be added without a row.

2. **`sim::Defaults` is its own header** (`sim/defaults.hpp`) so that the
   driver structs (`SimulationOptions`, `TrBdf2Options`) can initialise
   from it without including the facade. Open question 2 answered: two
   pairs, by strategy (1e-5 / 1e-8 MNA variable step, 1e-6 / 1e-9 exact),
   because they are the values `simulate()` has always used.

3. **`RunOptions` is flat with optionals, not D2's nested variant.** It
   maps one-to-one onto the `simulate()` keywords the kernel reads, so the
   wrapper is a field copy and the table check covers it; the variant's
   structural refusal (a fixed-step field cannot be written on a variable
   step) is replaced by the table check, which also covers the keywords
   that are Python attachments (observers, streams, MMC arms). "Not set" is
   `std::optional` / `None` everywhere; no sentinel.

4. **Silent ignores removed (decided per the proposal: refuse by name).**
   Before, warned-then-ignored or ignored outright:
   - `rtol`, `atol`, `dt_init` on the fixed step (warning);
   - `integrator`, `stiffness_threshold`, `h_bdf2` on pwl / trbdf2 / auto
     (warning);
   - on the exact engine, ignored with no word: `enable_nonlinear_refresh`,
     `max_newton_iterations`, `tol_newton_dx`, `tol_newton_res`,
     `enable_newton_line_search`, `enable_newton_lm`,
     `max_event_iterations`, `control_tick='state'`;
   - `max_event_iterations=0` on trbdf2 (replaced by 16);
   - `tol_newton_dx=0` / `tol_newton_res=0` on trbdf2 (replaced by 1e-9).
   The first eight are refusals now; the last is honoured (zero is a value,
   as on pwl). Only `max_newton_iterations=0` follows the proposal's
   warn-then-refuse (a `DeprecationWarning` for one release).

5. **Loosened, not tightened:** the exact engine accepted no
   `max_dt_halvings` at all; `max_dt_halvings=0` (no retry) is accepted now
   on every engine, as on trbdf2 before — no engine lacks "no retry".

6. **Stage A (`_plan_run`, `RunPlan` in Python) was not built.** The Python
   `RunPlan` of `add-immutable-circuit-ir` (circuit, ties, preflight)
   exists already; the options are resolved by the kernel from one
   `RunOptions` instead (Stage B, task 9), which is what removes the
   scattered defaults. The composition still lives in `simulate()`.

7. **The facade runs pwl and trbdf2; the exact engine is refused by name.**
   It is composed in Python (`_dsed_dispatch.run_dsed_from_builder`); moving
   it is not a facade job. C blocks and graph-driven sources are refused by
   name too (they are composed by `_control_plan` in Python).

8. **Undriven switches: today's per-engine behaviour kept** (pwl
   all-CLOSED + a diagnostic, trbdf2 all-OPEN, 'auto' without `dt` refuses).
   Open question 1 (one policy) is a BREAKING change for a later PR
   (task 11.3), not taken here.

9. **`simulate()` does not yet run through `Simulation`** (task 11.1). It
   resolves its options through the same kernel functions, so its results
   are the facade's by construction; the parity test
   (`test_simulation_object_equals_simulate_bit_for_bit`) compares both on
   pwl and trbdf2.

10. **`PulsimError` is created in the extension, not in `errors.py`.** The
    kernel's exception translators must name the Python class at throw
    time, so the base and the kernel-raised classes (`UnsupportedError`,
    `ConvergenceError`, `OptionsError`) are made in `bindings.cpp` with two
    bases (the standard one and `PulsimError`); the Python-raised ones
    (`Cancelled`, `NameNotFoundError`) add `PulsimError` to their bases. No
    `errors.py` re-export module: `pulsim.<Class>` is the one name.
    `NetlistError` and `SingularError` are not added: no raise site uses
    them yet (task 8.2), and a class nothing raises is a promise. The C++
    side is a mix-in (`sim/error.hpp`, `PulsimError::message()`), not a
    `std::exception` subclass, so `catch (const std::exception&)` stays
    unambiguous.

11. **Raw `run_transient_trbdf2` sentinels removed.** `max_event_iterations`,
    `max_newton_iterations`, `newton_roundoff_budget` are `None` by
    default; 0 is a value (the first two refuse it, as `to_trbdf2_options`
    and `to_simulation_options` do).

12. **Batch-13 options get a row when they land, not before.** Adding a
    `simulate()` keyword is one `kRunOptionTable` row (engines, unset
    kind, default, why) plus, when the kernel reads it, one `RunOptions`
    optional and a line in `to_simulation_options` / `to_trbdf2_options`;
    `test_the_table_covers_every_simulate_parameter` fails until the row
    exists. Planned: `device_path` ('legacy' = not requested; a new
    `Unset` kind like `Legacy`), `mode_selection` gaining `kTrBdf2` (a
    one-bit change), a monitor tick kind (an `add_tick` variant on the
    facade), controller-state / tick-origin snapshot blocks (fields of
    `SolverSnapshot`, which `Simulation::snapshot()` already returns
    whole). No placeholder field is added now: a field nothing reads
    would be the silent ignore this change removes.

13. **simulate()'s fixed overhead is held by construction, not by timing.**
    The shared Mac's load swings timings by +-50%, so the gate was checked
    with a deterministic count of Python bytecodes executed per call
    (`sys.settrace` opcode events, 6-branch buck): base 2308 (pwl, 20
    steps) / 3033 (trbdf2), this change 2266 / 3026. To get there the
    table check filters "not set" values in C (`itertools.compress`), the
    options are filled in C++ (`_simulation_options_kw`,
    `_trbdf2_options_kw`: no Python attribute writes), the option snapshot
    is a literal (test-checked against the table) instead of `locals()`,
    and five in-function `from . import` on the hot path became module
    handles. The kernel time is unchanged (same drivers, same options;
    goldens identical).

14. **simulate() on the kernel object, engine by engine.** The `'pwl'` and
    `'trbdf2'` runs go through `sim::Simulation` (goldens, stateful,
    engines and options compares identical). Choices that keep the bits:
    the object owns the cache (`Simulation.cache`, built on first use), so
    the run's cache is the object's; the initial state and
    `start_from_dc_op` apply to the first run call only (a continuation
    is the snapshot's); the first call's tick grid has a NaN origin (the
    run's t0, as the raw drivers get it) and continuations keep the
    original t0; a Python schedule's `next_edge_after` is read on the
    fixed step only (`run_transient_trbdf2` never read it); `restore(s,
    at_snapshot_time=False)` keeps simulate()'s "an explicit t_start
    wins"; the preflight is simulate()'s (`auto_regularize=False` on the
    object, which receives the tied circuit); C blocks are composed by
    simulate() and passed as attachments (`controls_composed=True`).
    `pulsim._pulsim._run_simulation(sim)` is a module function so a
    profiler sees the kernel run as one C call, as it saw `run_transient`.
    Still direct: `mmc_arms` / `on_cache` (they need the cache before the
    options exist: `mmc_arms` forces `max_dt_halvings = 0`), `sweep()`'s
    replay, the C++ chain fast path, and the exact engine (its driver is
    composed in `_dsed_dispatch.py`, owned by the event-queue and exact
    tracks). Measured in one process, the object path is not slower than
    the direct one (43.7 vs 44.2 us per call through a builder; 39.8 vs
    42.8 us through a Circuit).

15. **Integration batch 14a merged (656b894f); every new keyword is a row.**
    `device_path` is row 49 (pwl, trbdf2; `Unset::Legacy`; a
    `RunOptions` field passed to both drivers). The exact engine now runs
    controllers on its event queue, so `step_observer`, `closed_loops`,
    `controller_period` and `control_tick` became `kEvery` /
    `Unset::Always` (no engine refuses them by the table; an every-step
    observer on a variable-step engine keeps its own refusal, feature
    `step_observer`); `Unset::Label` had no row left and was deleted.
    Monitors are `add_tick(..., monitor=True)` (trbdf2 reads them; pwl
    ignores the flag, as `run_transient` does). The object's resume reads
    the v5 snapshot's `tick_origin` / `tick_next_k` when it has one per
    tick source (simulate()'s `_resume_tick_origins` rule), on a
    `restore` and on a continuation alike; the pickle itself is the
    binding's (`SolverSnapshot`), so the object writes v5 / 17 fields.
    `test_the_table_covers_every_simulate_parameter` now names its
    exclusions (`_NOT_A_ROW = {"builder"}`) and fails on a keyword in
    neither. `mode_selection='auto'` and the exact-route options are not
    in 656b894f's `simulate()`; they become rows when they land (12).

16. **The exact engine is not on the object yet (hand-off).** Its run is
    composed in two places: `_dsed_dispatch.run_dsed_from_builder`
    (integrator routing by diode count and ticks, the shadow/guard event
    step `_shadow_h_e`, IC mapping, the default mask, the poll warning,
    the bridge fallbacks) and `python/dsed_bindings.cpp`
    (`run_*_native_builder`: diode predicates, ticks, the mode guard,
    `EdgeSearch` / `poll_window`, the full-state reconstruction). Putting
    it on `sim::Simulation` byte-identically means moving the binding's
    composition into a core header (`dsed/builder_run.hpp`) that the
    binding and the object both call, then porting the dispatch's rules.
    Not started here: `dsed_bindings.cpp` is being edited on
    `feat/core-a-complementarity` (11 commits ahead), and moving ~400 of
    its lines now would hand that track a large conflict. Do it right
    after that branch is integrated. The object keeps refusing
    `engine='exact'` by name (DECISIONS 7).

17. **`mmc_arms` / `on_cache` on the object: the open question is the
    pool.** Both hooks take the run's cache before the run (`Simulation
    .cache` gives it: built on first use, kept). But the object stamps
    into its OWN builder's pool (`circuit.to_builder()`), while
    `make_mmc_thevenin_driver(mmc_arms, _caller_builder, cache, ...)` and
    the electro-thermal `on_cache` hooks read and refactor through the
    caller's builder. On the direct path the cache is built on that same
    builder, so their writes reach the solve; through the object they
    would reach a different pool. Checked for `mmc_arms`: its driver
    writes only through `cache.refactor_parametric` (mmc_thevenin.py
    ~line 206, "the caller's builder is not touched"), but it reads the
    caller builder's `branch_id` / `node_from` / `node_to` and checks
    `a._builder is not builder`, so it can move first only once the
    object's builder (`circuit.to_builder()`, after the preflight ties)
    is shown to keep that numbering; the `on_cache` hooks are user code and the shipped ones are
    unchecked. The successor must route their pool access through
    `sim.builder` (or prove they only touch the cache) before `_via_sim` drops its `not mmc_arms and on_cache is
    None` clause, then compare `test_mmc*`, `test_electrothermal*` and
    the goldens bit for bit. `mmc_arms` also needs `max_dt_halvings = 0`
    in the `RunOptions` (set before the object is built: the refusals
    above it stay as they are).
    Trap for that change: the C++ chain fast path (`cxx_chain`, decided
    after the hooks) calls `run_transient_with_chain` on the LOCAL
    builder's graph and pool; a cache taken from a pre-built object
    belongs to the object's builder, so that path must keep its own
    cache (or the chain must move onto the object) before `mmc_arms`
    goes through `Simulation`.

18. **Hand-off list (2026-11-18).** Next, in order: (a) the exact engine on
    the object (16), after `feat/core-a-complementarity` is integrated;
    (b) `mmc_arms` through `Simulation` (17: builder numbering, the chain
    fast path); (c) `on_cache` (17: user hooks and the pool); (d) Stage A
    (tasks 1-7). Seen in passing, not fixed: `losses.impulse_losses`
    reads `rec.t` but the exact engine's reinit records reach Python as
    `SimpleNamespace` from dicts (`_dsed_dispatch._result_from_native`),
    which is fine; a raw `run_*_native_builder` dict record would not be.
    Not verified here: Eigen 3.4.0 (the C++ touched is option plumbing,
    no sparse code).
    State at hand-off: 9fbbdb2a + 09b5ff34 + this commit are LOCAL, not
    pushed: the full ctest build (156 steps after the merge) did not
    finish in this session, and no tip is pushed without it. Next agent:
    `zsh .scratch/build.sh ctest`, run ctest, then push. Bytecode count
    per simulate() call (`.scratch/opcount.py`, 6-branch buck): pwl 2462
    vs 2398 at 656b894f (+64, above the DECISIONS 13 gate of "not above
    base"; not investigated), trbdf2 3028 vs 3159.

19. **The +64 bytecodes on pwl (18) were the object route's own cost, not
    a merge item; removed, not re-based.** Counted per line with
    `.scratch/opcount.py` (sys.settrace opcode events; 6-branch buck) on
    656b894f and 3835a4ac and diffed by line text: the base's
    `_validate_engine_kwargs` work and option attribute writes were gone,
    but the object route added `_opt_values`, two `refused()` calls (the
    second inside `_trbdf2_blockers`, which built its own 13-entry dict),
    the `_run_on_simulation` setter probes and a 5-clause `_via_sim`
    boolean. Fixes, all behaviour-free: `_trbdf2_blockers` reads
    simulate()'s `_opt_values` through the pseudo-engine row
    `_ro.TRBDF2_ROUTE` (the 13 routing rows only: `mode_selection` on a
    dt-less 'auto' run stays a refusal, not a route; tested);
    `refused()` skips its comprehension when no non-falsy row is set;
    `_run_on_simulation` returns before the setter probes when `kw` has
    only its three base keys; `_via_sim` is an `if`; the pwl integrator
    check tests the (usually None) integrator first. Result: pwl 2394
    (base 2398), trbdf2 3012 (base 3159), after the hooks change below.
    The count stays a local tool: it depends on the interpreter version,
    so no CI test asserts it (STATE.md CI lessons).

20. **`mmc_arms` and `on_cache` run on the object: one cache, numbering
    checked once.** The object is built first for a hooked run (on the
    same `RunOptions`; mmc's `max_dt_halvings = 0` is set before them),
    and `builder` / `cache` become `Simulation.builder` /
    `Simulation.cache`, so the MMC driver's and the hook's
    `refactor_parametric` reach the pool the run solves. The C++ chain
    fast path keeps that cache and builder when a hook took it (a hook
    that returns None leaves the chain observer in place; tested bit for
    bit against the hook-free run). The hooks resolve ids on the CALLER's
    builder: `_check_run_numbering` compares node count, names and the
    caller's branch records + names against the run's builder (ties may
    only append) and refuses by keyword otherwise; a `Circuit` caller is
    its own lowering. `on_cache` receives `_OnCacheView`: the run's cache
    with `build` / `build_lazy` refused by name (they re-key every factor
    on another dt); `refactor_parametric` is kind-checked in C++. What
    cannot be made safe and is not: a hook that writes through the
    caller's builder (`b.pool.update_*`) changes a builder no run reads,
    on either route since add-immutable-circuit-ir; documented in the
    view's docstring, not detectable without a pool fingerprint. Options
    are now validated before the hooks run (a refused option no longer
    calls the user's hook first). Oracle: every simulate() result of
    test_mmc_thevenin, test_mmc_arm_builder,
    test_bidirectional_electrothermal and the MMC example (26) is
    byte-identical to 656b894f (`.scratch/hooks_bitid.py`); golden /
    stateful / engine / option compares identical.
    Still off the object: `sweep()`'s recipe replay (`_PWL_RECIPE`) and
    the exact engine (16).

21. **Two behaviour notes of 19/20 (from the fresh-context review).**
    (a) simulate()'s broad handlers around `builder.initial_state()` and
    `state_var_names()` now catch `AttributeError` only, and the one
    around `_switch_census` `(AttributeError, TypeError)`: they existed
    for builder stand-ins (test doubles, older binaries). A real builder
    raising anything else there is a kernel error and now reaches the
    caller instead of being swallowed (the ICs one would have run the
    circuit from zero). Only the `_run_circuit is None` stand-in path can
    see the difference; no in-repo caller does.
    (b) On the paths that still build their own cache (`_kernel_run`,
    `sweep()`'s replay, stand-ins), the cache is now built after the mmc
    refusals and the count checks (it used to be built before them): a
    run with a bad option AND a circuit whose cache cannot be built now
    reports the option. The view also refuses `share_symbolic`.

22. **Hand-off (2026-11-18, 22:15).** Done this session (all Python;
    no C++ touched since 9fbbdb2a): 19 (gate under base), 20 (mmc_arms /
    on_cache / chain on the object), 21, Stage A 1.4 and the simulate()
    part of 1.3. LOCAL, not pushed: 73adff8b, 0a45b8a4, 832e11d5,
    ae449172 and this commit, on 3835a4ac. The full ctest build
    (`zsh .scratch/build.sh ctest`, log `.scratch/build-ctest.log`) stood
    at 28/146 under a load average of ~80; the Python verification set
    (`zsh .scratch/dod.sh fin2`, logs `.scratch/*_fin2.log`) was running.
    Next agent: when both are green, push the tip; if the build is still
    running, let it finish (it is incremental). Then, in order: (a) the
    exact engine on the object (16) once `feat/core-a-complementarity` is
    integrated; (b) `sweep()`'s native replay (`_run_pwl_points` with a
    `SimulationOptions` recipe, sweep.py ~359-386) onto `RunOptions` /
    the object, a C++ binding job; (c) Stage A 1.3's one-level-down
    broad-handler scan; (d) Stage A 2-7 only if the owner still wants a
    Python plan (DECISIONS 6: the kernel resolves options; the route,
    compose and finalize still live in simulate()).

23. **Stage A built (tasks 1-7): plan -> engine table -> finalize.** DECISIONS 6
    said Stage A would not be built; the owner asked for it on 2026-11-19, as a
    Python-only refactor with an absolute invariant (results, warnings,
    refusals and result attributes unchanged). `simulate()` is now
    `plan = _plan_run(**locals())` and `_finalize(_ENGINES[plan.engine](plan),
    plan)`; the pieces, in `__init__.py`: `_plan_run` (keywords, `solver=`,
    `LoadedCircuit`, validation, preflight via `_apply_ties`, `resume_from`,
    the initial state, `_compose`, the sensitivity refusals, `_route`,
    `_compose_for`, the engine's kernel options), the runners `_run_pwl` /
    `_run_trbdf2` / `_run_dsed` (they read only `plan`), `_finalize(out,
    plan)`; the dataclasses in `python/pulsim/_plan.py`.
    - **Name.** The plan class is `SimPlan`, not D1's `RunPlan`: `pulsim.RunPlan`
      is public (the circuit record `result.plan` carries) and is not renamed;
      the plan holds it as `circuit_plan`.
    - **`_finalize(out, plan)`, not `(result, plan)`.** The pwl run composes
      part of its drive at run time (below), so a runner returns a
      `RunOutcome` (result + the drive as finally composed + the kernel
      object's builder).
    - **Warnings keep their location.** Every `warnings.warn` that moved one
      frame deeper got `stacklevel + 1` (each helper is called from one
      depth only), so a warning still names the caller's line, and Python's
      once-per-location filter counts the same warnings. Oracle: a pytest
      plugin records (test, category, message, file, line outside pulsim)
      for the whole suite; identical to the base after every group. Two
      tests call `_trbdf2_warn_stats` directly: their warnings now point one
      pytest frame deeper (inside pytest either way).
    - **The plan is frozen, not pure.** It holds mutable objects (builder,
      control plan, the user's callables), and planning keeps today's side
      effects in today's order: `_apply_ties` regularises a builder stand-in
      in place (test doubles); pwl's `for_fixed_step` sets the control
      graphs' solver dt / horizon. Purity comes with
      `add-immutable-circuit-ir` / Stage B.
    - **Position-dependent blocks found (kept per engine, bit for bit; for the
      number-changing release):**
      1. *No `switch_fn` (`_undriven`, one function).* trbdf2 decides while
         planning (all open, silent). pwl decides in the run AFTER the cache
         hooks: the `on_cache` hook (user code), the MMC driver and the
         `Simulation` constructor can raise or warn before the
         "ALL CLOSED" warning. dsed decides inside `run_dsed_from_builder`
         after `_require_supported`, the tick refusals and the cache build.
         Lifting either into the plan would reorder that warning against
         those refusals. (Open question 1 / task 11.3 decides the policy.)
      2. *`mmc_arms` / `on_cache` (pwl).* Their composition needs the run's
         own cache (the `Simulation` object's), so it stays in `_run_pwl`;
         `plan.drive` holds the drive before them, `RunOutcome` after.
      3. *`progress` and `live_stream` (pwl).* Wired in the run after (1):
         `live_stream.attach()` is a side effect on the caller's object and
         can supply `should_continue`.
      4. *`resume_from` continues time on pwl / trbdf2 only.* It sat after
         the dsed return; dsed refuses `resume_from` earlier, so the planner
         guards it with `engine != "dsed"` (same behaviour, now explicit).
      5. *`mode_selection='auto'`.* pwl / trbdf2: resolved by `_route` (a
         warning for `max_event_iterations=0`, ordered before the integrator
         and table refusals, so `_route` keeps it inside). dsed: resolved in
         the dispatcher, except with `sensitivities` (planned).
      6. *`on_impulse='error'`.* pwl's kernel refuses at the event; dsed
         refuses in `_finalize` after the run; trbdf2 never records.
      7. *Option value checks.* `store_every < 1`, `max_event_iterations < 0`,
         `max_dt_halvings < 0` and the six `mmc_arms` combinations are
         checked in Python for pwl only (the table / kernel refuse them on
         the other engines). Since feat/core-branch-form-coverage the same
         pwl block first resolves the tri-state defaults of
         `discontinuity_restart` and the step split (`_plan.DEFAULT_*`, False
         today): the rule's default is not applied under `mmc_arms` (one
         `route_reasons` entry says so; an explicit True is still refused),
         and the split's default is on only where the rule resolved on
         (update-number-changing-release blockers 1.5 / 1.8).
      8. *`sweep()`'s recipe.* `_PWL_RECIPE` is now read once while planning
         (`plan.recipe`) instead of again in the run; equal unless a hook
         sets that context variable mid-call.
      9. *The exact engine's loss port (batch 14k, merged at fe75ee01).* A
         circuit with `set_device_losses` on engine 'dsed' refuses
         `integrator='bdf2'` and `t_start != 0` by name (feature
         `device_losses`) inside `run_dsed_from_builder`: below the
         dispatch, after the diode census's own `bdf2` refusal and before
         `_require_supported`; pwl and trbdf2 honour both. Kept there (an
         upstream hunk in the dispatcher, not in the old `simulate()` body;
         lifting it into `_route` would order it before the census refusal
         and the tick checks). A candidate for the plan when the exact
         engine runs through it (16).
      10. *`resume_from` on the exact engine (add-exact-propagator-strategy
         sessions 24-25, merged after 061e4099).* Item 4's guard stays (dsed
         resumes on its own absolute clock, so `t_start` is not rewritten).
         In the plan, above the route: an invalid snapshot whose run named why
         it kept none (`invalid_reason`) is refused by name (feature
         `resume_from`), and an exact-engine snapshot (controller kind 3) is
         refused by name on pwl / trbdf2. `_route` no longer lists
         `resume_from` among dsed's refused keywords (its table row is every
         engine). Engine-specific, in `_compose_for`'s dsed branch:
         `sensitivities` with `resume_from`, a tick grid the snapshot does not
         carry, and the `t_start` tick refusal skipped on a resume; in
         `run_dsed_from_builder`: bdf2, a relabelling `t_start`, recorder
         state, `initial_state`, an explicit `integrator='auto'` that would not
         reach the event-driven integrator, stateful-device histories; in
         `_run_dsed`: the snapshot's tick grid passed down and the
         controllers' state saved into the result's snapshot.
      11. *The exact engine's in-loop recorders, 'auto' snapshot, loss port
         with t_start (add-exact-propagator-strategy session 26).* Engine-
         specific, in `run_dsed_from_builder` (rk45 branch): the recorder feed
         is attached through `_recorders.ExactFeedSlot` (`attach_loop_feed(slot,
         "dsed")`; a fresh `t_start` run keeps the stored pass); the field-18
         refusal is gone (the feed continues the record; `simulate(recorders=)`
         refuses a snapshot's recorder state when this run cannot feed it); an
         'auto'-written snapshot (payload tag 101) resumes on 'auto' only (an
         explicit other integrator or control ticks are refused by name);
         `_mark_no_snapshot` no longer names 'auto'; the loss port's `t_start`
         refusal is gone (`t_offset` shifts its event times).
    - **6.2 left open.** `_finalize` already runs `_auto_check_voltage_sanity`
      on dsed results today (the arrays path); what differs is pwl's own
      inline check (`find_implausible_voltage` on the result, one broad
      handler). Unifying them changes warnings: for the release.
    - **Not done:** `plan.undriven` (D1's tuple of undriven switches; (1)
      decides it in the run), C++ `Simulation` for the exact engine (16).
    - **Fresh-context review (one reviewer, read-only, diff from f220a1da).**
      No engine sees a different option value, initial state, drive or
      refusal, or a different order. Fixed: `plan.features` listed
      `recorders` (never reachable: `recorders=` runs through
      `simulate_with_recorders` first) and raised `KeyError` on a plan built
      without `resolved_from`. Left, recorded:
      1. With `sensitivities=` (dsed), the near-miss warning of
         `sensitivity._compute` (`stacklevel=3`, public module, not moved)
         now names `_run_dsed`'s line instead of `simulate`'s. Both are in
         `__init__.py`, one call site each, so the user's view and the
         once-per-location count are unchanged. A warning the C++ engine
         raises during a run is likewise attributed to the runner's line.
      2. `_warn_newton_roundoff` via `_trbdf2_warn_stats` names `simulate`'s
         frame, not the user's (as before: an existing off-by-one, kept).
      3. `resolved_from` reads `explicit` for an inert value that is not
         the default (`progress=None`, `closed_loops=[]`), and the
         `yaml` / `solver` marks compare by identity (a YAML `t_start: 0.0`
         reads `yaml`). Metadata only; no engine reads it.
    - **Overhead (information; task 7.2 asks "not above 0.2").** Bytecodes
      per call (`.scratch/opcount.py`, 2-switch buck): pwl 2480 -> 3538,
      trbdf2 3317 -> 4351; ~670 of that is the frozen dataclasses'
      `__init__`. Best of 300, RC, 2 steps: pwl 34.4 -> 49.1 us, trbdf2
      194 -> 210 us. 7.2 stays open on that clause.

24. **Hand-off (2026-11-19, Stage A).** Built: tasks 2, 3, 4, 5, 6.1, 7 (one
    commit or more per group on `feat/core-p3-simulation-object`, each a
    pure move named in its message). Oracles after every group against the
    f220a1da base: full pytest (5705 -> 5710 passed, the new tests), the
    suite's warning set (414 = 414, per test, category, message, file, user
    line), golden / stateful / engines / options / hooks byte compares,
    `pwl_identity` 390/390, `trbdf2_identity` 371/371, `-m reference` 382,
    `reference_status` (file unchanged), examples 137, ruff, openspec,
    stubs. Open, for the number-changing release: 6.2 (one voltage check),
    11.3 (one undriven policy: item 1 of 23), the per-engine blocks 2-8
    of 23, `plan.undriven`, 7.2's overhead clause. `simulate()` is 375
    lines (306 docstring, 69 code; was 1846). Not run: `ctest` (no C++
    changed), mkdocs build.

25. **Task 7.2's overhead clause: most of Stage A's cost removed, not all.**
    Measured per function (`sys.settrace` opcode events, warm call, 2-switch
    buck, same `.so`; `.scratch/opcount_all.py`): pre-Stage A (214947c1)
    pwl 2551 / trbdf2 3380 / dsed 3993 bytecodes; Stage A as landed
    (b348f331) 3609 / 4413 / 5051; now 2834 / 3683 / 4348. Where Stage A's
    +1058 (pwl) went: the frozen dataclasses' `__init__` (one
    `object.__setattr__` per field) +502; `**locals()` into `_plan_run`
    and `dict(locals())` for `resolved_from` (1 bytecode each, but ~1 us
    each: `locals()` of a 50-parameter frame); the 45-keyword `_route`
    call and the 22-keyword plan constructor (CPython compiles a call with
    more than 30 stack slots to a dict built name by name: ~2 bytecodes per
    keyword); the runners' and `_finalize`'s prologues re-reading the plan;
    the eager `plan.diagnostics` tuple.
    - **Removed:** the records are `typing.NamedTuple`s built with
      `tuple.__new__` and every field in order (`_planning.new`): no Python
      frame, no keyword dict. Immutability: a tuple has no `__dict__`, a
      field cannot be set or deleted, `AttributeError` (frozen dataclasses
      raised `FrozenInstanceError`, a subclass of it). `simulate()` passes
      its arguments to `_plan_run`, and `_plan_run` to `_route`,
      positionally as two tuples of <= 30 names concatenated and starred;
      `resolved_from` keeps the values as a tuple (captured at call time,
      compared lazily). `plan.diagnostics` is a property over
      `route_reasons` (a tuple of strings). Fields read on rare paths are
      read where used in `_run_pwl` / `_finalize`. On the path but not
      Stage A's: six function-level `from . import` hoisted to module level
      (each costs `importlib._bootstrap.parent` / `_handle_fromlist`),
      `np.any(a != 0)` -> `(a != 0).any()` (numpy's Python wrapper).
      Checks: `test_positional_plan_calls_follow_the_signatures` (each name
      list equals the callee's parameters, by `ast`),
      `test_every_positional_record_has_its_arity`,
      `test_plan_fields_and_immutability`, `test_run_outcome_fields`.
    - **What remains (+283 pwl, +303 trbdf2, +355 dsed):** the cost of the
      layout itself: five calls instead of one body, the plan built and
      read back field by field. Removing it means merging the functions
      back; not done. Wall time (information only; RC, 2 steps, best of
      42 x 9 x 300 calls, the three trees interleaved, same `.so`): pwl
      43.1 -> 57.4 -> 43.3 us, trbdf2 236.4 -> 255.2 -> 220.9 us: the wall
      regression is gone within the machine's noise; the bytecodes that
      remain are cheap ones.
    - **Gate:** `python/tests/test_simulate_overhead.py`, a LOCAL-only
      ratchet (CPython 3.13 on darwin, skipped when `CI` is set): pwl <=
      2890, trbdf2 <= 3760, counted in a fresh interpreter (inside the
      suite, state earlier tests leave behind adds ~190). Lower the
      ceilings when the count drops.
    - Oracles vs b348f331 (clean `git archive` extract, same `.so`): pytest
      5784 -> 5788 passed (new tests; one skip fewer: `test_no_home_paths`
      skips outside a git checkout), warning set 418 = 418, goldens /
      stateful / engines / options / hooks identical, `pwl_identity`
      390/390, `trbdf2_identity` 370/371 (the one difference is the
      extract's absolute path inside a YAML loader message; equal with the
      path substituted).
    - **Merged fe75ee01 (batch 14k) after this, no conflict** (the PR head
      did not touch `__init__.py`). Oracles of the merged tip vs a clean
      `git archive` extract of fe75ee01 with its `.so`: pytest 5819 -> 5831
      passed (this branch's tests), warning set 425 = 425, goldens /
      stateful / engines / options / hooks identical, `pwl_identity`
      390/390, `trbdf2_identity` 370/371 (the same extract-path artifact),
      `-m reference` 383. The loss-port refusals are item 9 of 23.
      Bytecodes on the merged tip: 2834 / 3683 / 4374 (dsed: the PR head's
      own +26, 3993 -> 4019).

26. **The per-engine blocks of 23 get ONE release behaviour each, behind a
    mechanism whose default is today's (orchestrator decision 2026-11-19;
    branch `feat/core-release-options`).** Three mechanisms, the smallest
    per item: (a) a keyword resolved in the plan, `None` = today (only
    `undriven`); (b) one library switch `pulsim._plan.UNIFORM_ENGINE_RULES`
    (False today) for differences not worth a keyword; (c) kept per engine,
    documented, where the difference is the engine's own. The release values
    are data in `benchmarks/tools/next_defaults.py` section `PLAN` (applied
    by `next_defaults_pytest.py` and `nd.plan_defaults()`). With every new
    value at its default nothing a caller sees changes (oracles in 27).
    C++ changed: one row of `sim::kRunOptionTable` (`undriven`, every engine,
    never refused; the array grows 50 -> 51) so the table still covers every
    keyword (`test_the_table_covers_every_simulate_parameter`).
    1. **Undriven switches (item 1 of 23; task 11.3).** Today, pinned by
       `test_cross_cutting_on_every_engine.py` (`test_an_undriven_switch_is_
       closed_with_a_warning[pwl|exact]`, `..._is_refused_on_trbdf2`) and
       `test_undriven_policy.py` (`test_none_keeps_*`): pwl all CLOSED + one
       warning (decided in `_run_pwl` after the cache hooks); trbdf2 refused
       by name by the route's blocker (`UnsupportedError`, feature
       `switch_fn`) — `_undriven('trbdf2')`'s all-OPEN mask is reached only
       when the circuit has no controlled switch, or a closed loop without a
       gate; `auto` without dt raises the route's `ValueError`, with dt it is
       pwl; the exact engine all CLOSED + one warning (inside the
       dispatcher). Release: `'refuse'`. Mechanism (a): `simulate(undriven=
       None|'refuse'|'open'|'closed')`, a table row; `None` reads
       `_plan.DEFAULT_UNDRIVEN` (None today). Decided ONCE in `_plan_run`
       right after `_compose` (`_undriven_policy`), only when the composed
       drive has no `switch_fn` and a policy is set: the census's controlled
       bits (`_switch_census`; diode-owned bits are the solver's, so a
       diode-only circuit takes no policy) named by `switch_index_of`.
       `'refuse'` raises `UnsupportedError(engine=<asked>, feature=
       'switch_fn', device=<first>)` naming every switch and both remedies
       (`switch_fn=` / `closed_loops=`, or `undriven='open'|'closed'`),
       before the route, so `auto` refuses it the same way. `'open'` /
       `'closed'`: `plan.undriven = (policy, names)`; `_route` passes it to
       `_trbdf2_blockers`, whose switch blocker then does not fire (so `auto`
       without dt takes trbdf2); each engine builds the same native constant
       mask in `_undriven(engine, builder, stacklevel, policy)` where it
       always did (the exact engine through `run_dsed_from_builder(undriven=)`
       so its poll warning for a user `switch_fn` is not raised; the
       sensitivity run through `_ConstSchedule(n, closed)`, which has the
       edge oracle that path requires). One diagnostic, no warning:
       `plan.diagnostics` (code `undriven`) and `result.diagnostics
       ['undriven'] = {'policy', 'switches'}` on every engine. Tests:
       `test_undriven_policy.py` (each policy x pwl / trbdf2 / exact / auto:
       the waveform equals the circuit with the switch replaced by 1/g_off
       or 1/g_on on the same engine within 1e-9, and every engine equals the
       closed form within its own agreement; 'refuse' names `S_hi, S_lo` on
       every engine and through auto with and without dt; the library
       default is read only for None). Limits (reviewer, kept): the policy
       applies only when the composed drive has no `switch_fn` at all — a
       partial drive (one switch gated, another not) is not refused or
       named; `'refuse'` sits above the route, so it fires before an
       engine's own capability refusal (exact + thyristor: "no driver", not
       the gated-device refusal) and with `engine='auto'` the error's
       `engine` is `'auto'` (as the sensitivities refusal). `None` on the
       exact engine's `sensitivities=` run refuses (unchanged); `'open'` /
       `'closed'` run there. Profile: `PLAN["DEFAULT_UNDRIVEN"] =
       'refuse'`.
    2. **Count checks (item 7) and on_impulse (item 6): mechanism (b),
       `UNIFORM_ENGINE_RULES`.** Today, pinned by `test_release_uniform_
       rules.py`: `max_event_iterations < 0` is an `OptionsError` on pwl
       ("(0 disables event iteration)") and on trbdf2 in the kernel's own
       words ("(None = the default)"); the exact engine refuses all three
       counts by name, trbdf2 refuses `store_every` / `max_dt_halvings` by
       name (so "validation that runs for pwl only" was in fact only a
       wording and an ORDER difference); pwl checks the counts after the
       `mmc_arms` combinations (`store_every=0` with arms reads "decimation
       can drop the final state"). `on_impulse='error'`: pwl and trbdf2
       refuse at the event in the kernel (`pwl/reinit.hpp`, an ideal
       branch-form device makes the structure checker active), the exact
       engine records and refuses in `_finalize` after the run with
       `kind=''`; the exact engine's `integrator='bdf2'` never projects, so
       `'warn'` / `'error'` are silently ignored there (seen: zero records on
       the capacitor loop that records one on rk45). Release (switch True):
       `_uniform_checks` right after `_route` — one message per count on
       every engine that reads it (pwl's), before the arms; `integrator=
       'bdf2'` with `on_impulse != 'record'` refused by name (feature
       `on_impulse`); the exact engine's impulse refusal names the device
       kind (`pool.kind_of(...).name`, the kernel's `stored_kind_name`).
       NOT done: refusing at the event on the exact engine — its scheduler
       can retract a trial projection's record (`undo_reinit_records_`, four
       truncation sites in `dsed/scheduler.hpp`, owned by the exact-engine
       track), so a record is final only at the end of the run; the after-
       run refusal raises the same class and fields. Also not refused: a
       static source-capacitor loop / current-source cut-set at t_start on
       pwl / trbdf2 without an ideal device (the structure checker is
       inactive; seen: zero records). Profile: `PLAN["UNIFORM_ENGINE_
       RULES"] = True`.
    3. **Kept per engine (c).** `mmc_arms` / `on_cache` (items 2: the fixed
       engine's own cache), `progress` / `live_stream` (3: the per-step ring;
       `progress` also runs on the exact engine), the exact engine's loss-port
       refusals (9: its event clock). Every other engine refuses them by
       name through the option table. `sweep()`'s recipe (8) is read once in
       the plan since 23: nothing left.
    4. **Done without a mechanism (no caller-visible change).**
       `mode_selection='auto'` (item 5) is resolved in ONE place, `_route`
       (`_resolve_mode_auto(builder, engine, max_event_iterations,
       sensitivities)`, one rule per engine); the exact engine's rule (lcp
       with a PWL diode, else the settle; the settle with `sensitivities=`)
       moved from `run_dsed_from_builder` (now `mode_auto=` in, the dead
       `'auto'` branches removed) and from `_plan_run`. The resolution never
       warns or raises on the exact engine, so moving it above the dispatcher
       reorders nothing; `test_release_uniform_rules.py` checks the plan's
       record equals the result's on each engine. The voltage check (task
       6.2): the exact engine has run it since 23 (`_auto_check_voltage_
       sanity` on the arrays; `test_voltage_sanity_warns_on_every_engine
       [exact]`), so there is no new warning to flip; pwl's inline copy is
       replaced by the same function at the same frame depth (same caller
       line: `test_one_voltage_check_names_the_callers_line_on_every_
       engine`). `resume_from` / `t_start` (item 4): pwl and trbdf2 start at
       the snapshot's t when t_start is left 0.0 (an explicit t_start wins:
       the snapshot's state at that clock); the exact engine refuses by name
       (amended at integration batch 14o: the exact engine now resumes, on
       its own absolute clock, so its plan keeps `t_start`);
       one rule in `_plan_run`, and `plan.resolved_from['t_start']` reads
       `'resume_from'` when it applied.

27. **Hand-off of 26 (feat/core-release-options, 2026-11-19).** Verified with
    every new option at its default against an a67d3994 extract (same
    extension): full `python/tests` 6005 passed / 110 skipped / 8 xfailed
    (the extract: 5944 / 111 / 8 — `test_no_home_paths` skips outside git —
    plus the 59 new tests), the per-test warning set equal but one entry,
    the new `test_none_keeps_trbdf2_and_auto_refusals` pinning today's
    warning; goldens, stateful, engines, options and hooks byte compares
    identical; `pwl_identity` 390/390; `trbdf2_identity` 370/371 (the one
    difference is the extract's path inside a refusal message);
    `-m reference` 383; `reference_status` rc 0, `REFERENCE_STATUS.md`
    unchanged, its json identical; examples 138; ruff, `openspec validate
    --strict` 79, stubs `--check`, `mkdocs build --strict` clean; overhead
    gate pwl 2874 <= 2890, trbdf2 3700 <= 3760 (ceilings not raised);
    `pulsim_core_sim_tests` 1206 assertions pass on Eigen 5 and Eigen 3.4.0.
    Full ctest not run. Review (fresh context, read-only): defaults
    identical on 17 A/B scenarios; fixed — `run_dsed_from_builder` applies
    the plan's rule to an `'auto'` that reaches it unresolved, and the docs
    state that `None` refuses on the exact engine's `sensitivities=` run and
    that the policy applies only when nothing drives any switch; kept (26
    item 1 limits) — a partial drive is not refused, `'refuse'` precedes an
    engine's capability refusal, `engine='auto'` names `'auto'`. Blast radius
    of the profile with the two `PLAN` entries:
    `update-number-changing-release` DECISIONS section 3.

28. **Group 8 / 9.2 (typed errors, run diagnostics; feat/core-kernel-errors).**
    - **`errors.py` after all (overrides 10's "no re-export module").** The
      kernel's classes are still created by the extension (the translators
      name them at throw time); `pulsim/errors.py` is their one Python home
      (re-exports them, defines `NameNotFoundError`, moved there from
      `__init__.py` with `__module__ = "pulsim"`, and the `options_error` /
      `netlist_error` builders). `pulsim.errors.X is pulsim.X`.
    - **`NetlistError`** (`std::invalid_argument` + mix-in; Python
      `PulsimError`, `ValueError`; `.device`, `.node`): raised where the
      circuit itself is wrong and simulate() reaches it — the magnetic
      network with no reference (preflight), a pin on the wrong domain
      (`ir::Circuit`), a tie on a missing node (`with_ties`). The builder's
      119 `invalid_argument` throws are not converted (build time, not
      simulate()'s path; design D5 orders them after it).
    - **`NameNotFoundError` is NOT re-based under `NetlistError`** (design
      D5's table): that would add `ValueError` to a `KeyError`, and 58
      `except ValueError` handlers in the package would then catch a failed
      name lookup they let through today. It stays `KeyError` +
      `PulsimError`.
    - **`SingularError`** (`std::runtime_error` + mix-in) is thrown at the
      18 singular-matrix sites of `pwl/cache.hpp`, `dc_strategy.hpp`,
      `dc_assemble.hpp`, `pseudo_transient.hpp`, `solver/bdf1.hpp` (not the
      four of `trbdf2_transient.hpp`: another track's file). The engines'
      catch blocks wrap it in `SimulationAborted` unchanged; the
      `SimulationAborted` constructor records `singular()` from the
      exception in flight (`singular_in_flight()`), so no engine catch block
      is edited. Python: `pulsim.SingularError(SimulationAborted)`, raised
      only for a wrapped abort. A raw `SingularError` (no engine wrap, e.g.
      a DC operating point alone) keeps pybind's `RuntimeError`: as a
      `SimulationAborted` it would be caught by `periodic.py`'s
      `except ConvergenceError` and reported as "not converged".
    - **8.2's scope = simulate()'s own layer:** the `_SIMULATE_BODY`
      functions, `_resolve_loaded_circuit`, `_dsed_dispatch.
      _validate_engine_kwargs` / `run_dsed_from_builder`'s entry checks,
      `_control_plan._check_fixed_periods` (`test_simulate_path_raises_
      are_typed`; one allowed `RuntimeError`: a broken install). 32
      `raise ValueError` became `OptionsError` (`.option`) or
      `UnsupportedError`; the reserved `integrator=` keeps
      `NotImplementedError` via `_UnsupportedNotImplemented`; the
      variable-step route refusal is `UnsupportedError` like its sibling.
      Not converted: the DSED bridge's internal errors (`_builder_bridge`:
      control flow of the bridge fallbacks) and the analysis modules.
    - **Broad handlers:** the 13 of `__init__.py` are typed catches; none
      catches `ValueError` + `RuntimeError` together except the lookups
      that wrap a pool accessor (`IndexError`, `ValueError`, `TypeError`:
      std::out_of_range / invalid_argument of a wrong device kind), and no
      refusal is raised inside those. The post-run voltage checks and the
      trace attachment no longer catch `ValueError` / `RuntimeError`.
    - **Diagnostics (8.3): recorded as emitted, not emitted from the
      result.** Design D6's `_emit_diagnostics(result)` (warn once per
      diagnostic at the end) would move every warning's attributed line to
      one site, change their order against exceptions, and lose those of an
      aborted run. Instead `_plan.emit(code, message, category, stacklevel)`
      warns at the same site with `stacklevel + 1` (same frame, same
      `__warningregistry__`) and appends `Diagnostic(code, message,
      category)` to the run's list (a `ContextVar`, set and reset by
      `simulate()`; nested runs and threads keep their own). The list lands
      on `result.diagnostics["messages"]` (a tuple; the existing dict keeps
      its keys). Routed: the 24 `warnings.warn` sites of `__init__.py`
      (test: none left). Not routed: other modules' warnings
      (`_dsed_dispatch`, `_control_plan`, analysis modules).

- **run_until's cursor on the fixed engine (fix/core-rule-mask-cycle-and-split-resume).** A
  closed PI buck (T = 1e-5, dt = 5e-7, 20 T) stopped at `run_until(7 * T)` and continued ended at
  3.510740 V against 3.511247 V (−5.068e-4 V) with the restart rule + split; 0 with the split
  off or the rule off. Mechanism (measured): 7 * T = 7.000000000000001e-05 is one ulp above
  the grid point 140·dt = 7e-05 where the run stops (`expected_step_count` floors with a 1e-9
  pad); `final_snapshot.t` = 7e-05 but `t_cursor_` = 7 * T, so the next call's
  `t_start != snapshot.t` and `run_transient` restarted the grid from 7 * T instead of
  continuing it. The split then took the edge at the stop instant on the other side of an
  ulp. Stops at the grid's own times (`times[k]`) were already exact for every k tried (1, 2,
  60, 139-150, 399, closed and open loop); 3 * T (2 ulps off) read −2.69e-3 V. Not tied to the
  D11 control-tick line: the open-loop PWM moves too (6.0e-14 V), and it is the cursor, not the
  tick queue (not measured on the pre-D11 tree). The write-up's guess (an event at the
  continuation's start taken on the grid instead of located) is the effect; the cause is the
  grid restart. Fix: when the snapshot's `t` is within 1e-9·dt of the requested `t` (the
  step count's own pad) and the run is not at `t_end`, the cursor takes the snapshot's `t`,
  as `restore()` does. No saved-state change (the snapshot already held `t`, `grid_origin`,
  `grid_step`); a pickled snapshot resumes through `restore()` as before. A repeated
  `run_until(t)` (or a `t` within that window of the cursor) still refuses (review: with the
  cursor an ulp below `t` it ran a zero-length call instead). Reviewer sweep: every k·dt
  (k = 1..399) and (k/20)·T, k·T and a multi-stop, rule + split, closed and open loop: 818 / 818
  bit-identical each.

