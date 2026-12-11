Throttle every build and run on the shared Mac: `-j2`,
`nice -n 15 taskpolicy -b`, one build-heavy job at a time.

Thresholds below are targets derived from the review's time split and
from the edge counts of the probe circuits (estimates, not prototyped).
A missed threshold is reported to the owner with the new time split; it
is not waived.

## 1. Baseline (before any change)
- [x] 1.1 Confirm the harness has `trbdf2` goldens (states and sample times) for the buck, the VSI and the RLC ladder, and an analytic reference set; add the three probe circuits from the pre-change build if missing — partial (2026-12-01, reviewer): the recipe exists — `update-linear-time-assembly/probes/golden_baseline.py` records `times`, `states` and the trbdf2 stats of `buck_trbdf2`, `vsi_trbdf2`, `rlc1502_trbdf2` (compared by `benchmarks/tools/trbdf2_identity.py --goldens`), and the analytic set runs on trbdf2 (`REFERENCE_STATUS.md`, 27 cases); missing: no trbdf2 golden is stored in the repository (`record` writes to the ignored `.scratch/golden`, `benchmarks/goldens/` has only `pwl/`) — done 2026-12-10: `benchmarks/goldens/trbdf2/trbdf2_identity.json`, written by `benchmarks/tools/trbdf2_identity.py record benchmarks/goldens/trbdf2 --goldens` (digests of every result array, times and states included, bit for bit, and every stats key) for the nine `trbdf2` cases of `update-linear-time-assembly/probes/golden_baseline.py` (buck, VSI, RLC ladders n = 152 / 1502, Shockley rectifier n = 51 / 483, Shockley buck, MOSFET Level-1, transformer); `shockrect483_trbdf2` added to its `CASES`. Recorded on the 3.2 development line, extension built at 3c7b86c0 (macOS, Eigen 5); recorded twice, byte-identical, and `compare` reads 9/9 identical. A LOCAL gate (this machine, this build), as the tool says; the `.npz` arrays themselves are not committed (the n = 1502 ladder is 30 MB)
- [x] 1.2 Record (golden probe counters; VSI 20 ms 16,548 / 16,337 / 3,198 as expected) `event_hits`, `event_refactors`, `event_builds`, `n_accept`, `n_reject`, `n_solves` with `perf/p5_events.py`. Expected on this branch: buck 10 ms 20,885 / 25,115 / 5 / 20,413; VSI 20 ms 16,548 / 16,337 / 3,198 / 16,396; RLC n = 1502 2 ms 2,847 / 1,442 / 1 / 2,143
- [x] 1.3 Record wall time per run, best of 3 (`perf/p1_basic.py` rows 5 and 7, `perf/p2_scale.py` row 8)
- [x] 1.4 Record heap allocations per `solve_at` refactor with the `test_zero_alloc` harness
- [ ] 1.5 Record the error of each analytic reference at the default tolerances — not recorded (DECISIONS 9: when part 3 starts); part 3 lives only on the parked branch `perf/core-trbdf2-factor-reuse`

## 2. Part 1 — byte-budgeted event table (bit-identical)
- [x] 2.1 `EventEntry::approx_bytes()`; event table bounded by the segment byte budget; eviction after the throwing steps; counter `event_evictions`
- [x] 2.2 Remove `kMaxEventEntries`; update `num_event_entries` / `num_alt_dt_values` docs and the tests that assume 8
- [x] 2.3 Goldens: `trbdf2` states and sample times `np.array_equal`
- [x] 2.4 Counter test: on the VSI, `event_builds` equals the number of distinct masks solved and `event_evictions == 0`
- [x] 2.5 Tight-budget test: evictions occur and the result equals the unlimited-budget run

## 3. Part 2 — allocation-free refactor (bit-identical)
- [x] 3.1 `G` and `C` scattered on the union pattern per entry; in-place `J[k] = G[k] + inv_dt·C[k]`; unit test: bytes equal to `G + (1/dt)·C` for 100 `dt` values per reference mask
- [x] 3.2 `factorize` work vectors and L/U capacity kept as solver members
- [x] 3.3 Zero-alloc test: the second and later refactors of a resident entry perform 0 heap allocations
- [x] 3.4 Goldens identical; LU unit and scaling tests pass
- [x] 3.5 Measure as in 1.3 (parts 1 + 2 only). Accept when the VSI wall time is ≤ 0.7 × baseline and no case is slower — measured vs the pre-track build: VSI 0.53×, buck 0.58×, RLC n = 1502 0.90×, all other cases 0.91–1.01× (DECISIONS.md 8)

## 4. Part 3 — grid and factor slots (BREAKING, off by default until 6)
- [ ] 4.1 `quantise_down(h, m)` with `frexp`, a literal table and `ldexp`; unit tests: result ≤ h, result > h / 2^(1/m), idempotent, identical bits for a fixed list of inputs — 2026-12-01: parked, unmerged branch `perf/core-trbdf2-factor-reuse` (e1539ef2, built, parked for default-path cost) has it (`step::quantise_down`, `test_controllers.cpp`); not on this tree — review 2026-12-05: group 4b's 4b.2 carries this function too; this line stays open with it
- [ ] 4.2 (not doing: superseded by part 3's redesign as a separate instantiation, group 4b, DECISIONS 15) Option `step_grid_per_octave` (C++ options, binding, `simulate()` passthrough); 0 = continuous — 2026-12-01: parked, unmerged branch `perf/core-trbdf2-factor-reuse` (e1539ef2, built, parked for default-path cost) has the C++ option and binding keyword, no `simulate()` passthrough (its DECISIONS 12); not on this tree
- [ ] 4.3 (not doing: superseded by part 3's redesign as a separate instantiation, group 4b, DECISIONS 15) Single quantisation point after the clamp; exemptions for `h_max`, `h_lo` and landing steps; stat `n_offgrid_steps` — 2026-12-01: parked, unmerged branch `perf/core-trbdf2-factor-reuse` (e1539ef2, built, parked for default-path cost) has the quantisation point, exemptions and `n_offgrid_steps`, no test pins the exemptions; not on this tree
- [ ] 4.4 (not doing: superseded by part 3's redesign as a separate instantiation, group 4b, DECISIONS 15) Factor slots: four grid slots (LRU) and one scratch slot per entry; `solve_at` takes the on-grid hint; counters `event_slot_evictions`, `event_analyses` — 2026-12-01: parked, unmerged branch `perf/core-trbdf2-factor-reuse` (e1539ef2, built, parked for default-path cost) has it (`GridSlot`, `test_multi_dt_cache.cpp` 'grid slots'); not on this tree
- [ ] 4.5 With `step_grid_per_octave = 0`: goldens identical to parts 1 + 2 — 2026-12-01: parked, unmerged branch `perf/core-trbdf2-factor-reuse` (e1539ef2, built, parked for default-path cost) has it (trbdf2 identity 380/380 with the grid off); not on this tree
- [ ] 4.6 (not doing: superseded by part 3's redesign as a separate instantiation, group 4b, DECISIONS 15) Counter test (structural): `event_builds + event_refactors` ≤ off-grid solves + distinct on-grid `(mask, dt)` pairs + `event_slot_evictions` — 2026-12-01: parked, unmerged branch `perf/core-trbdf2-factor-reuse` (e1539ef2, built, parked for default-path cost) has it partial (the bound is false by one factorization per fresh build, its DECISIONS 13); not on this tree

## 4b. Part 3 as a separate instantiation (design 2026-12-01, DECISIONS 15; supersedes the parked branch's code for 4.2–4.4 and 4.6)
- [ ] 4b.1 Measure first: (a) a disassembly-diff script for the TR-BDF2 run function, its lambdas and `solve_at` (normalised addresses and names), validated on base vs a byte copy (empty diff); (b) the split with a behaviour-free `GridSteps` (`kGrid = true`, no quantisation, no slots) and the two new struct members (the options and stats fields, part of the parked `E3`'s unlocalised cost): extension text size and binding-TU compile time base vs tip, default-instantiation disassembly diff, LTO cost table on the trbdf2 cases (≥ 7 rounds, control copy). Gate: empty default diff and cost inside the control; otherwise stop and record where the code moved
- [ ] 4b.2 `step::quantise_down` + `step_grid_per_octave` (last member of `TrBdf2Options`) + `n_offgrid_steps` (last member of `TrBdf2Stats`) + the once-per-run dispatch in `run_transient_trbdf2`; `GridSteps` quantises after the clamp (exemptions `h_max`, `h_lo`, run end), no slots yet; `integrator='esdirk43'` with the grid refused by name; the option validated at the dispatch (0, 1, 2, 4, 8). Gate: 4b.1's default diff still empty; identity tools with the grid off; with the grid on, `n_accept` ≤ 1.20× on buck, VSI and RLC 1502 and the unit tests of 4.1
- [ ] 4b.3 Slots in `GridSteps` (run-local, ≤ 4 per mask, LRU; one cache accessor, no cache data member; one lookup per mask change, re-found after a build or an eviction). Re-find after a mask change, a build / eviction, or any `solve_at` exception (Catch2: a singular refactor followed by a retry on the same mask); slot bytes inside the segment byte budget. Gate: the 4.6 bound including the fresh-build factorization (the parked off-by-one); grid-on survey: RLC 1502 ≤ 0.65× instructions per run, buck ≤ 1.0 factorizations per accepted step and ≤ 0.95× instructions (the swap mechanism read 1.308 and 1.039× on the parked `E`: if it does not get there, say why before going on); default diff empty; LTO cost table inside the control
- [ ] 4b.4 Section 5 on the grid instantiation (5.1–5.5), then the decision of DECISIONS 11; if 4b.1 fails or the owner does not want the large-linear-network case, close part 3 with the numbers of DECISIONS 15
  - decided 2026-12-10 by the maintainer under the owner's delegation of 2026-12-10: no, the large-linear-network case is not pursued in 3.x. Before part 3 is closed, one discrepancy must be explained: event refactors per accepted step on 3.1.0 are 1.86 (buck), 2.31 (VSI) and 0.75 (RLC ladder 1502) (measured by an independent review on 2026-12-10; its notes are not kept in the repository), worse than the "today" values of 5.4 (1.23, 1.00, 0.67). Possibly the same restart-step cost as `update-3.0-follow-ups` 13.10; not diagnosed. Part 3 stays open

## 5. Part 3 — measurement and accuracy gate
- [ ] 5.1 Measure `m` ∈ {2, 4, 8} on the three probe circuits: `n_accept`, `event_refactors`, wall time, reference error; fix the default — needs the parked branch `perf/core-trbdf2-factor-reuse` merged first (not on this tree)
- [ ] 5.2 Accuracy: every analytic reference within 1.25 × its baseline error at the default tolerances, and inside the engine's stated tolerance; `n_forced_accepts`, `n_chatter_breaks` and `n_held_diode_redecided` not above baseline — needs the parked branch `perf/core-trbdf2-factor-reuse` merged first (not on this tree)
- [ ] 5.3 Step-count gate: `n_accept ≤ 1.20 × baseline` on each probe circuit — needs the parked branch `perf/core-trbdf2-factor-reuse` merged first (not on this tree)
- [ ] 5.4 Reuse targets: `event_refactors ≤ 0.30 × n_accept` on the buck (1.23 today), `≤ 0.40 × n_accept` on the VSI (1.00 today), `≤ 0.10 × n_accept` on the RLC ladder (0.67 today) — needs the parked branch `perf/core-trbdf2-factor-reuse` merged first (not on this tree)
- [ ] 5.5 Wall-time targets for the same `t_end`: buck ≤ 0.5 × baseline, VSI ≤ 0.5 × baseline, RLC n = 1502 ≤ 0.7 × baseline — needs the parked branch `perf/core-trbdf2-factor-reuse` merged first (not on this tree)
- [ ] 5.6 (not doing: 3.0.0 shipped without the step grid, and DECISIONS 15 puts 5.4 / 5.5 out of reach for the buck and the VSI, so by DECISIONS 11 the default stays off) Hand 5.1–5.5 to the owner for the accuracy sign-off the review asked for — decided 2026-11-29 (DECISIONS 11): the TR-BDF2 step-grid default flips in this release only if 5.1–5.5 pass; no separate sign-off; open until they are measured

## 6. Default flip (after sign-off)
- [ ] 6.1 (not doing: 3.0.0 shipped without the step grid, and DECISIONS 15 puts 5.4 / 5.5 out of reach for the buck and the VSI, so by DECISIONS 11 the default stays off) Default `step_grid_per_octave = 4` (or the value fixed in 5.1) — needs the parked branch `perf/core-trbdf2-factor-reuse` merged first (not on this tree)
- [ ] 6.2 (not doing: follows 6.1, the step-grid default was not flipped) Sweep tests and docs that pin `n_accept`, sample counts or sample times on `trbdf2`; regenerate the `trbdf2` references — needs the parked branch `perf/core-trbdf2-factor-reuse` merged first (not on this tree)
- [ ] 6.3 (not doing: follows 6.1, the step-grid default was not flipped) Cross-engine agreement suites pass at their existing tolerances — needs the parked branch `perf/core-trbdf2-factor-reuse` merged first (not on this tree)

## 7. Docs
- [x] 7.1 (parts 1-2 entry only) CHANGELOG: parts 1–2 under performance, part 3 under numerical changes with the migration line
- [x] 7.2 KNOWN_LIMITATIONS: landing steps still refactor; memory per mask
- [x] 7.3 (`docs/solvers.md` unchanged, DECISIONS.md 10) `docs/solvers.md`, `docs/performance-tuning.md`, `docs/internals/layer4-pwl-state-space-cache.md`; stubs for the option and the new counters

## 8. Verification
- [x] 8.1 `ruff`, `pytest`, `ctest`, `openspec validate --all --strict`, stub check, `test_zero_alloc`
- [x] 8.2 (parts 1-2 counters only: `event_builds`, `event_evictions`) CI regression test on counters only (`event_builds`, `event_evictions`, the structural bound of 4.6, the ratios of 5.4); no wall-clock assertion
