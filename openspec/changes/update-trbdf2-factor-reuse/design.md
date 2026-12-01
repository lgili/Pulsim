## Context

TR-BDF2 with γ = 2 − √2 solves both stages with the trapezoidal matrix
at `dt = γh`, so one factor per `(mask, h)` serves a whole step
(`solver/trbdf2_transient.hpp:25-33`). The engine reaches that factor
through `PwlStateSpaceCache::solve_at(mask, γh, …)`. Because the cache
is built with a placeholder `dt`, every TR-BDF2 solve goes through the
event-entry table, never through the primary segments (the probe shows
0 primary segments built).

An event entry holds the `(G, C, b)` split, one solver analysed once and
one factor at `current_dt`. A new `dt` on a resident mask is a numeric
refactor; a new mask is a full build; the table is capped at 8 entries.

Measured today: 1.23 refactors per accepted step on the buck, 1.00 on
the VSI plus 3,198 full builds, 0.67 on a ladder with no switch at all.

Constraints: the LTE test and its tolerances are not touched; the
thread-local solve workspace stays; `-ffp-contract=off` stays; step
bounds and estimator belong to `update-trbdf2-error-control`.

## Goals / Non-Goals

- Goals: a mask is built once; a `(mask, h)` pair that recurs is a hit;
  a refactor allocates nothing; parts 1 and 2 bit-identical; part 3
  with an explicit accuracy gate and an off switch.
- Non-Goals: changing the controller's law, exponent or safety factor;
  fewer events; a shared symbolic analysis across masks; reuse of an
  old factor at a different `h` (modified Newton).

## Decisions

- **Byte budget, one knob.** `set_segment_budget_bytes` already bounds
  the lazy segment table; the same value now bounds the event table,
  each table accounted separately. `EventEntry::approx_bytes()` counts
  `G`, `C`, `b` and every resident factor. Eviction is LRU and happens
  after everything that can throw, as today.
  - Alternative: raise the constant to 128. Rejected: an MMC visits
    thousands of masks; a count says nothing about memory.
  - Alternative: a second setter. Rejected: no user asked for one.
- **A factor is a pure function of `(mask, dt)`.** The matrix is
  `G + (1/dt)·C` on both the build and the refactor branch, the column
  ordering depends only on the pattern, and `factorize` has no memory
  of earlier values. So which entries are resident cannot change a
  result. This is why part 1 is bit-identical; the goldens verify it.
- **In-place combine keeps Eigen's arithmetic.** `G` and `C` are
  scattered once onto the union pattern, absent entries stored as
  `+0.0`; `J[k] = G[k] + inv_dt · C[k]` is then the per-entry operation
  of `e.G + (Real{1} / dt) * e.C`.
- **Factorisation work vectors become solver members.** `pinv`, `x`,
  `xi`, `rstack`, `pstack`, `visit` are kept between calls; the L/U
  arrays are cleared, not released. `factorize` is non-const and
  already mutates the factor, so it was never safe to call concurrently
  on one solver; `solve` keeps its thread-local buffer.
- **Grid: `m` levels per octave, default 4, rounding down.**
  - Rounding down keeps `h_used ≤ h_proposed`, so the controller's
    safety margin only grows and the LTE test is unchanged.
  - `m = 4`: a step loses at most 16 % (about 8 % on average), and the
    step grows only when the controller asks for ×1.19 or more. That
    deadband is the mechanism: BDF codes hold `h` until the proposed
    ratio is large enough to pay for a new factorisation.
  - Alternatives: `m = 2` (loses up to 29 %, fewer levels), `m = 8`
    (8 %, twice the distinct factors). Task 5.1 measures 2, 4 and 8
    before the default is fixed.
  - Alternative: round to nearest. Rejected: it can exceed the proposal
    by up to 9 % and turn an accepted step into a rejected one.
- **The grid is absolute and computed without libm.** `h = c_j · 2^e`
  seconds with `c_j` four literal constants. Quantisation is
  `frexp` + table compare + `ldexp`, all exact, so the step sequence is
  the same on every platform and does not depend on `t_end` or
  `h_init`. Alternative: `exp2(floor(m·log2 h)/m)`. Rejected: libm
  results differ in the last bit between platforms.
- **One quantisation point.** The step is quantised once, at the top of
  the step loop after the clamp to `[h_lo, h_max]`
  (`trbdf2_transient.hpp:1086`) and before the landing truncations.
  Accept, reject and Newton-failure paths all pass through it.
  Exemptions: `h == h_max` (a constant, itself a perfect key); a result
  below `h_lo` (use `h_lo`); landing steps.
- **Four grid slots and one scratch slot per mask.** Each slot is a
  solver with its own factor, keyed by the exact `dt`. The stepper
  tells `solve_at` whether the solve is on the grid. Grid solves use
  the grid slots (LRU among them); off-grid solves use the scratch slot
  only, so a landing step never evicts a reusable factor.
  - Alternative: one slot per mask (today). Rejected: around an edge a
    mask alternates between the post-edge step and the steady step.
  - Alternative: no hint, promote on second use. Rejected: both stages
    of a step use the same `dt`, so every landing step would be
    promoted.
  - Without `update-linear-time-assembly` each slot runs its own
    symbolic analysis on first use (`event_analyses` counts them); with
    it the slots share one.
- **Off switch.** `step_grid_per_octave = 0` disables quantisation and
  the hint (every solve uses one slot), which reproduces parts 1 + 2
  exactly. It is the oracle for bit-identity and the migration path.

## Risks / Trade-offs

- Rounding down costs steps: up to 19 % more accepted steps in the
  worst case → gate `n_accept ≤ 1.20 × baseline` per reference circuit;
  the saving must outweigh it in wall time.
- A coarser `h` sequence can interact with the edge-parity step memory
  and with the chatter guard → the chatter, forced-accept and
  held-diode counters must not rise on the reference set.
- Memory: up to five factors per mask → inside the byte budget (a
  fixed-engine VSI segment measured 1.5 KB; the default budget is
  1 GiB).
- Two **BREAKING** TR-BDF2 changes (`update-trbdf2-error-control` is
  the other) would regenerate references twice → land both in one
  release.
- The targets in tasks.md, and the 0.30 ratio in the spec delta, are
  estimates → baseline first; a missed target is reported, not waived,
  and the spec delta is revised before the default flips.

## Migration Plan

1. Counters and baseline.
2. Part 1, then part 2, each against the `trbdf2` goldens.
3. Part 3 behind `step_grid_per_octave`, default 0 until the accuracy
   gate passes and the owner signs off; then default 4, references
   regenerated, CHANGELOG entry under numerical changes.
4. Rollback: set the option to 0.

## Open Questions

- Grid density `m` (2, 4 or 8) and slot count: accept "decide by the
  measurement in task 5.1", or fix `m = 4` now?
- Should part 3 ship in the same release as
  `update-trbdf2-error-control`, so `trbdf2` references change once?
- Keep `step_grid_per_octave` as a permanent option, or remove it one
  release after the default flips?
- Is one byte budget applied to each table acceptable, or should the
  two tables share a single total?

## Part 3 as a separate instantiation of the run (design 2026-12-01; tasks 4b, DECISIONS 15)

**Status.** Part 3 was built on `origin/perf/core-trbdf2-factor-reuse` (ca199cd7 gated, e1539ef2
not gated; hand-off `p4-mosfet/.scratch/fr/HANDOFF.md`) and parked on cost: identity held (trbdf2
380/380, pwl 388/388, exact 36/36 × 2) but the default path, with the grid off, got slower
(LTO, 7 rounds, control a byte copy): buck_trbdf2 +0.50 %, bridge_trbdf2 +0.36 %, vsi_trbdf2
+0.24 %. The owner's direction: the grid run is a separate instantiation chosen once per run, so
the default instantiation is literally today's code.

**What the variant packages located (11 interleaved rounds, % vs base, buck / bridge / vsi).**
The cache change alone +0.35 / +0.17…0.25 / +0.20; the same with `solve_at`'s body reverted
+0.08 / +0.04 / +0.10, so about half is `solve_at`'s own changed out-of-line body (the grid test
and an atomic counter on the build path: the fast path's disassembly was the same); an extra
`EventEntry` member alone +0.08 / +0.01 / +0.08; the stepper change alone (the 4-argument solve
lambda) +0.10 / −0.02 / +0.05; the hint as cache state instead of a parameter still +0.42 /
+0.25 / +0.25; a side table with `solve_at` byte-for-byte the base (`E`) +0.23 / +0.31…0.33 /
+0.04, of which +0.18 / +0.23 / +0.08 remain with the lambda plain (`E3`), i.e. in the stepper's
and options' and the cache's new members. A member-function-pointer dispatch (`E2`) was worse
(+0.39 / +0.50 / +0.10). These are the dead ends: any change to `solve_at`'s body, to
`EventEntry`, to the cache's data members, or to locals of the run's frame costs on the default
path.

**Goals.** A grid run with factor slots, reachable by `step_grid_per_octave > 0`; the default run's
machine code unchanged (checked by disassembly, not only by timing). **Non-goals.** The grid with
`integrator='esdirk43'` (never hinted on the parked branch: refused by name); Newton circuits (a
full Newton refactors every iteration: the parked survey measured 0.97× on the Shockley buck and
1.00× on the saturable inductor; saving there needs a chord Newton, out of scope); flipping the
default (DECISIONS 11: only if 5.1–5.5 pass).

**What is templated on what.** The engine's integrator pattern (`trbdf2_transient.hpp:3623-3625`:
`tb_take` and its siblings are generic lambdas `[&]<bool kE = false>`, instantiated twice inside
`run_twin` at `:5385-5402`, chosen once per run) shares one frame: every `ed_*` local exists in
both instantiations (the "captured outside kE (MSVC)" lines at `:3626`, `:3840`, `:4286`). The
parked `E3` still cost +0.18…0.23 % with `solve_at` byte-equal and the plain solve lambda; the
hand-off places it in "the stepper / options / cache members" without localising it further. A
grid `bool` on the phases would keep the grid's locals in the shared frame, the one of those
sources this design can remove by construction, so the grid goes one level up:

```cpp
namespace detail_trbdf2 {
struct ContinuousSteps { static constexpr bool kGrid = false; /* no data */ };
struct GridSteps       { static constexpr bool kGrid = true;  /* m, slot table, hint, counters */ };
template <class Steps>
SimulationResult run_impl(/* run_transient_trbdf2's parameters */);   // today's body
}
inline SimulationResult run_transient_trbdf2(/* unchanged signature, trbdf2_transient.hpp:421 */) {
    if (opts.step_grid_per_octave > 0) [[unlikely]]
        return detail_trbdf2::run_impl<detail_trbdf2::GridSteps>(...);
    return detail_trbdf2::run_impl<detail_trbdf2::ContinuousSteps>(...);
}
```

Inside `run_impl`, every grid line is `if constexpr (Steps::kGrid)`: the quantisation after the
clamp (the parked `step::grid_step`, exemptions for `h_max`, `h_lo` and the run's end), the
per-step on-grid hint, and the one solve point (`solve_dispatch`, `:892-896`, whose
`cache.solve_at(...)` call becomes `steps.solve(cache, ...)` only in the grid instantiation, so the
single-solve-point test keeps one site). The grid's locals (`h_grid`, the hint, the slot table)
are members of a `GridSteps` object constructed only in that instantiation, so
`run_impl<ContinuousSteps>`'s frame holds exactly today's locals. The `esdirk` branch of
`run_twin` is compiled out of the grid instantiation (`if constexpr (!Steps::kGrid)`).
`TrBdf2Options::step_grid_per_octave` and `TrBdf2Stats::n_offgrid_steps` go at the END of their
structs (no existing member's offset moves); they are the part of `E3`'s unlocalised cost this
design keeps, so 4b.1's behaviour-free split includes both and measures them. The option is
validated where it is read, in the dispatch (0, 1, 2, 4 or 8, else `OptionsError`: the parked
branch validated it in the binding only).

**Where the slots live.** In `GridSteps`, a run-local table: per mask, up to four on-grid factors
(LRU) as the parked branch had. The cache gains no data member and `solve_at`, `EventEntry` and
the resident lookups are untouched. The cache gains one accessor (a member function template,
emitted only where it is instantiated) that returns the event entry of a mask, so `GridSteps`
can do what the parked `E` did inside the cache: before `solve_at(mask, dt)`, swap a slot's
factor into the entry when the slot holds `dt` (then `solve_at` takes its hit path, unchanged);
before an on-grid miss would refactor, move the entry's on-grid factor into a slot. So the factor a
solve uses is always the entry's own. The event table is a `flat_map` (`pwl/cache.hpp:2922`), so
an entry pointer is invalidated by any insert or erase: `GridSteps` keeps the last mask's entry
and slot set and re-finds them when the mask changes, when the cache's
`event_builds + event_evictions` moved, and after ANY exception out of `solve_at` (a singular
refactor erases the entry and throws without moving a counter, `pwl/cache.hpp:1905-1906`, and
TR-BDF2 retries the same mask at a smaller step, `trbdf2_transient.hpp:3709-3712` and `:929`;
review, 2026-12-01). That is one lookup per mask change where `E` did two to three per solve.
Slot bytes are counted with `EventEntry::approx_bytes()`'s rule against the segment byte budget,
slots evicted before entries (the parked gap: slots outside the budget).

**Binary size and compile time.** The second instantiation duplicates the run function and its
lambdas, minus the ESDIRK phases. Measured on today's development package
(`p3-stepper/python/pulsim/_pulsim.cpython-313-darwin.so`, symbol address gaps): the TR-BDF2 run
and its lambdas occupy about 229 KiB of 6.5 MiB of text (the fixed engine's 338 KiB), so the
second copy adds up to ~3.5 % of the extension's code. Compile time of the binding translation
unit grows by roughly the share of that function in it; not measured. Mitigation if it matters:
an explicit instantiation of `run_impl<GridSteps>` in its own source file of the extension with
`extern template` in the binding, so the grid copy compiles in parallel and is laid out apart.

**Identity and cost gates.** (1) Codegen identity, before any timing: disassemble the default
instantiation's run function, its lambdas and `solve_at` in the base and the tip package (both
LTO, same `pkg.sh` layout), normalise addresses and symbol names, diff; validated first on base
vs a byte copy (empty diff). An empty diff makes the default path's cost a layout question only.
(2) The identity tools with the grid off (pwl every cell, trbdf2 380/380, exact 36/36 × 2). (3)
The LTO cost table (≥ 7 interleaved rounds, control copy): the default instantiation inside the
control's spread; the layout floor of this measurement is 0.17 % on `buck_pwl` and ~0.05 % on
the trbdf2 cases (AGENT_RULES). (4) With the grid on: the accuracy and step-count gates of
section 5.

**Is the gain worth it (expected numbers, parked tables).** Instructions per run, grid on vs
off, LTO tip (slots inside the cache, `solve_at` changed: the mechanism this design forbids):
RLC ladder n = 1502 0.623×, buck 0.932×, VSI 0.987×, transformer 1.024× (slower). With the
swap-into-entry mechanism this design adopts (`E`): RLC 0.621× (kept), buck 1.039× instructions
and 1.308 factorizations per accepted step (against 0.934 in the survey), so the buck's gain is
NOT shown for this mechanism; the hand-off blames `E`'s per-solve lookups, which is not
measured. Factorizations per accepted step, survey, m = 4: buck 1.857 → 0.934, VSI 2.313 →
2.063, RLC 0.746 → 0.010, transformer 0.101 → 0.029; Newton circuits 12.10 → 11.64 (Shockley
buck) and 7.72 → 7.72. `n_accept` +3 … +16 % (inside
task 5.3's 1.20). Section 5's targets: 5.4 (buck ≤ 0.30, VSI ≤ 0.40 refactors per accepted
step) and 5.5 (buck and VSI ≤ 0.5× wall) are out of reach on these numbers (the rest are off-grid
landing and probe solves); 5.5's RLC ≤ 0.7× is met. So, by DECISIONS 11, the default would stay
off, and the instantiation buys an opt-in ~0.62× for large linear networks (measured on both
mechanisms) and at best ~0.93× on a linear buck (measured only on the forbidden one) at the
price of a second copy of the run (+~229 KiB, every future TR-BDF2 change
compiled and gated twice). Recommendation: build slices 4b.1–4b.2 (they are cheap and settle the
codegen-identity question); build the slots (4b.3) only if 4b.1 shows an empty default diff and
the owner wants the large-linear-network case; otherwise close part 3 with these numbers.
