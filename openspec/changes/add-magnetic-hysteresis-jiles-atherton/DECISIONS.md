# Decisions — add-magnetic-hysteresis-jiles-atherton

1. **Group 1 (the kernel device) is in scope for the coming release
   (2026-11-29, the owner's delegate, close-out pass 2026-11-29).** It was "deferred to a follow-up release". The
   in-loop device already exists (`add_hysteretic_inductor`, one Newton
   flux branch with JA state `(H, M)`); task 1.4 is ticked on that
   evidence and `test_hysteretic_core_in_loop.py`. 1.3 (no BDF1 path) and
   1.5 (`H`, `M`, `B` only by `bh_loop` replay, no `dM/dH`) are partial.

2. **Open question (recorded 2026-11-30, close-out pass 3; not resolved): which integrator
   advances `M` — forward Euler or RK4?** Task 1.3's note says the header and the Python replay
   disagree. The two texts:
   - `core/include/pulsim/magnetics/hysteretic_inductor.hpp:17` ("Forward-Euler sub-stepping on
     |dH|") and `:125`–`:126` (the loop: sub-steps of at most `max(a/2, 1)` A/m, "forward Euler
     diverges when |dH| ≳ a"). The header says it "mirrors `python/pulsim/hysteresis.py`" (line 5).
   - `python/pulsim/hysteresis.py:731`–`:735` (`HystereticInductor.bh_loop`: "the same RK4
     sub-stepping" as the in-loop device), which matches
     `core/include/pulsim/models/jiles_atherton.hpp:162` and `:253`–`:270` (RK4 on `dM/dH`, at
     least `substeps_min = 8` sub-steps of `a/4`).
   So the kernel has two JA integrators: the in-loop device (`models/jiles_atherton.hpp`, RK4,
   replayed exactly by `bh_loop`) and the standalone `magnetics/hysteretic_inductor.hpp` (forward
   Euler), whose claim to mirror the Python module is not true of the integrator. Open: whether
   the forward-Euler path is still reachable from a public entry point, and if so whether it is
   retired or moved to the RK4 law. Nothing was changed by this record.

3. **Decision 2 resolved (2026-11-30, small-specs sweep): the RK4 device law is right; the
   Python model now uses it.** Measured with `probes/ja_integrator_convergence.py` against a
   fine-step reference of the JA ODE (RK4 with Jiles' guard, sub-step a/2000, the step's own
   direction), last of 3 cycles, area = ∮H dB, Br and Hc on the descending leg:

   | case (400 steps/cycle)        | forward Euler (old `JilesAthertonModel`) | device RK4 (`ja_replay`) |
   |-------------------------------|------------------------------------------|--------------------------|
   | si_steel_m19 major, Hmax 10a  | area −63.9 %, Br −66.2 %, Hc −66.7 %      | ≤ 0.01 %                 |
   | si_steel_m19 minor, Hmax 0.5a | area +19.1 %, Br +8.8 %, Hc +0.6 %        | ≤ 0.03 %                 |
   | ferrite_n87 major             | area −24.4 %, Br −23.6 %, Hc −25.5 %      | ≤ 0.01 %                 |
   | ferrite_n87 minor             | area +73.3 %, Br +58.2 %, Hc +31.1 %      | ≤ 0.04 %                 |

   At 100 steps the old si_steel major-loop area was negative (−864 against 2548 J/m³); at 2000
   steps the major-loop error fell to −13 % / −5 % but the minor-loop error stayed (+21 % /
   +74 %): besides its step error, forward Euler without the guard integrates a different
   law. `pulsim.JilesAthertonModel.update` now runs the device law (`hysteresis._dM_dH`, RK4,
   sub-steps ≤ a/4, ≥ 8, direction = sign of the step's dH); it then matches the reference to
   0.00 % at 400 steps (`ja_convergence` "after" run) and the device's replay within 2 %
   (test_python_model_agrees_with_the_in_loop_device_law). Numbers that moved: CHANGELOG
   [Unreleased] "Fixed (numbers change)". The C++ `magnetics::JilesAthertonModel`
   (`magnetics/hysteretic_inductor.hpp`, forward Euler) is NOT changed: it is unreachable —
   its only entry, `add_hysteretic_inductor_to_chain`, throws "removed", and nothing else
   includes or instantiates the class. Retiring it is a C++ change left for a gated pass.
   Retired 2026-11-30 (fix/core-small-items): the header is deleted (nothing else lived there;
   its only includer was python/bindings.cpp); `CxxBlockChain.add_hysteretic_inductor` keeps
   its signature and throws the same "removed" message from the binding, so
   test_hysteretic_inductor_cpp_adapter.py still sees the refusal by name.

4. **Task 1.3's separate BDF1 path near saturation is not done (the owner, 2026-12-01).** The
   flux branch is integrated by the engine's own rule (trapezoidal on pwl, TR-BDF2 on the
   variable-step engine) and `M` by RK4 sub-stepping on |dH|, which decision 3 measured at
   ≤ 0.04 % of a fine-step reference on major and minor loops of two materials; a second
   integrator near saturation would be an engine change with no measured error to fix.
   Reverse: a case where the RK4 law misses its reference near saturation.
