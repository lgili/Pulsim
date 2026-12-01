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

15. **Part 3 parked on default-path cost; redesigned as a separate instantiation (2026-12-01).**
    Parked branch `origin/perf/core-trbdf2-factor-reuse` (ca199cd7 gated, e1539ef2 not), hand-off
    `p4-mosfet/.scratch/fr/HANDOFF.md`. Identity held; the default path with the grid off cost
    +0.50 / +0.36 / +0.24 % (buck / bridge / vsi trbdf2, LTO, 7 rounds). Variant packages
    located it: about half is `solve_at`'s changed out-of-line body, ~0.08 an `EventEntry`
    member, the rest stepper / options / cache members; a side table with `solve_at` byte-equal
    still cost +0.18…0.23 and lost the buck's gain to per-solve lookups (1.039× instead of
    0.932×). Design (design.md "Part 3 as a separate instantiation"): `run_impl<Steps>` with
    `ContinuousSteps` (today's body) and `GridSteps` (quantisation, hint, slot table), chosen once
    in `run_transient_trbdf2`; no cache data member, `solve_at` untouched, slots run-local, one
    lookup per mask change; ESDIRK × grid refused. The integrator's in-frame `kE` pattern is not
    reused because the grid needs its own frame locals. Gate order: codegen identity of the
    default instantiation by disassembly first, then identity tools, then the LTO cost table.
    Expected gain from the parked tables: RLC 1502 0.62×, buck 0.93×, VSI 0.99×, transformer
    1.02×, Newton circuits none; 5.4 / 5.5 out of reach for buck and VSI, so the default stays
    off (entry 11). Size: the run is ~229 KiB of the extension's 6.5 MiB text (development
    package), the duplicate up to ~3.5 %.
