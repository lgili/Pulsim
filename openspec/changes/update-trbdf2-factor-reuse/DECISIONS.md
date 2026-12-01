# Decisions taken while implementing (parts 1-2 only)

Format: question → option taken → why → how to reverse.

1. **Scope** → parts 1 (byte-budgeted event table) and 2
   (allocation-free refactor) only. Part 3 (geometric step grid and
   factor slots, tasks 4-6) is not started. → Part 3 changes results
   and needs the owner's accuracy sign-off (task 5.6). → Implement
   tasks 4-6 on top of this change.

2. **One budget per table or one shared total (open question 4)** →
   one budget applied to each table, accounted separately, as the
   design's "Byte budget, one knob" decision proposes. → No new setter;
   the event table cannot starve the segment table or the reverse. →
   Sum both tables' bytes against the one value in the eviction loop.

3. **Eager mode** → the event table is bounded in eager and lazy mode
   alike (the segment table never evicts in eager mode). → Event
   entries are created on demand in both modes, so the eager argument
   ("the caller asked for all 2^N factors") does not cover them. →
   Guard the eviction loop with `lazy_`.

4. **Budget 0** → disables event eviction too (unbounded), as it does
   for segments. → Same meaning of the one knob. → None needed.

5. **What an entry stores** → `J` at its current `dt` plus `G` and `C`
   scattered onto `J`'s pattern (`std::vector<Real>`), instead of the
   `G` and `C` matrices. → The in-place combine needs the values on
   `J`'s pattern; keeping the matrices as well would double the
   memory. `approx_bytes()` counts `J` (values, indices, column
   pointers), both value arrays, `b` and the solver's `factor_bytes()`.
   → Store the matrices again and recombine through
   `SegmentAssembler::combine`.

6. **Static (`dt = 0`) entries** → still re-assembled from the static
   template on a refactor (not allocation-free). → TR-BDF2 never solves
   at `dt = 0`; the guarantee in task 3.3 is for a resident entry at a
   new `dt > 0`. → Store the static `J` values too and copy them.

7. **Error message on a failed refactor** → built before the entry is
   erased. → It reads `J`, which now lives in the entry (it was a local
   copy before). → None; required for correctness.

8. **Task 1.3 / 3.5 wall time** → measured with the golden probe's
   `perf` mode, interleaved with the parent commit, best of several
   runs; reported, not asserted. The machine is shared and loaded
   (run-to-run spread ±25 %), so the "≤ 0.7 × on the VSI" acceptance
   is judged on those numbers and recorded in tasks.md as measured.

9. **Task 1.5 (analytic reference errors)** → not recorded. Parts 1-2
   are bit-identical (goldens `np.array_equal`), so every error is
   unchanged; the baseline errors matter for part 3's gate. → Record
   them when part 3 starts.

10. **`docs/solvers.md`** → not changed: it has no text on TR-BDF2's
    factor caching to update. The design text lives in
    `docs/internals/layer4-v7-multi-dt-cache.md`,
    `layer4-pwl-state-space-cache.md` and `docs/performance-tuning.md`.

11. **Task 5.6 (2026-11-29, the owner's delegate, close-out pass 2026-11-29).** The quantised TR-BDF2 step grid
    becomes the default in this release only if 5.1–5.5 pass; no
    separate owner sign-off is needed. If any fails, the default stays.

12. **4.2 `simulate()` passthrough (2026-12-01)** → not added. A new
    `simulate()` keyword is a run-option-table row, a snapshot entry and a
    passthrough, and the fixed engine's bytecode ceiling
    (`test_simulate_overhead.py`) had 8 bytecodes of room (2882 / 2890).
    The option is reachable from C++ (`TrBdf2Options`) and the low-level
    `run_transient_trbdf2` binding, which is enough to measure task 5.
    → Add the row when the default flips (task 6.1), with the ceiling
    re-measured.

13. **The on-grid hint only places a miss (4.4)** → every resident factor
    at `dt` is a hit whatever the hint; the hint decides only where a miss
    is factored (a grid slot, else the entry's own factor = the scratch
    slot). With the grid off no solve is ever on the grid, no slot exists,
    and `solve_at` takes today's path: the off switch is bit-identical by
    construction (identity 380/380). The engine's hint is `dt ==
    dt_grid`, the stage factor dt of a step whose h is the grid value
    chosen at the top of the step (h_max and h_lo count: they recur).
    Known gaps (reviewer, 2026-12-01; grid on only): an entry first built
    by an on-grid solve keeps that factor in its scratch slot, so the next
    off-grid solve re-keys it (one extra factorization per mask, and the
    spec's "an off-grid solve SHALL NOT evict an on-grid factor" holds
    only from the second factor on); `integrator='esdirk43'` steps are
    quantised but never hinted (its factor dt is 2·γ_E·h); grid slots are
    not counted against the byte budget until the entry's next rebuild
    (at most four per mask); `TrBdf2Options::step_grid_per_octave` is
    validated by the binding only (a C++ caller's 3 hints every step).

14. **Survey (2026-12-01, single run each, instructions = whole
    `simulate()` call / accepted step)**. Factorizations per accepted step
    (cache builds + refactors; Newton: its own count):

    | circuit | grid off | m = 2 | m = 4 | m = 8 | instr total m=4 / off |
    |---|---|---|---|---|---|
    | buck 4 ms (linear) | 1.857 | 0.890 | 0.934 | 0.993 | 0.89 |
    | VSI 20 ms (linear) | 2.313 | 1.990 | 2.063 | 2.119 | 0.98 |
    | RLC n = 1502 2 ms (linear) | 0.746 | 0.005 | 0.010 | 0.020 | 0.56 |
    | transformer 2 ms (linear) | 0.101 | 0.015 | 0.029 | 0.053 | 0.98 |
    | Shockley buck 1 ms (Newton) | 12.10 | 11.39 | 11.64 | 11.81 | 0.97 |
    | saturable L 2 ms (Newton, stateful) | 7.72 | 7.72 | 7.72 | 7.71 | 1.00 |

    n_accept moved +5 % (buck m = 2), +4 % (VSI), +16 % / +7 % / +3 %
    (RLC m = 2 / 4 / 8): inside task 5.3's 1.20. The 5.4 targets (buck
    0.30, VSI 0.40) are out of reach of grid slots alone: what remains
    are off-grid solves (each edge's landing and probes, solved at a dt
    that never recurs); on the VSI those are most of the traffic. Newton
    circuits refactor every iteration (one analysis per run, measured
    `analyses = 1`; 4.0 iterations per solve), so the grid cannot save a
    factorization there: that needs a modified (chord) Newton, a design
    non-goal. Tasks 5.1-5.6 are not measured.
