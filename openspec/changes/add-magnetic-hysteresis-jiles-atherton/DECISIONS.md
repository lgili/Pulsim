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
