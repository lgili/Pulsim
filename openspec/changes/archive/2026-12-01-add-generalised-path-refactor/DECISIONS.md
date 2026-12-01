# Decisions — add-generalised-path-refactor

## 1. Delta rebased after `replace-klu-with-pulsim-sparse-lu` was archived (2026-11-30)

`replace-klu-with-pulsim-sparse-lu` was archived on 2026-11-30 (owner's delegate), which rewrote the
base text of `pwl-rank1-update` "Single-Bit Gray-Code Partial Refactorization" and created the
`pulsim-sparse-lu` capability. This change's delta was made to modify the requirements as they now
read, with its intent kept:

- `specs/pwl-rank1-update/spec.md` "Single-Bit Gray-Code Partial Refactorization": starts from the
  new base text (`DirectSolver::partial_refactor`, `PulsimSparseLuSolver` default, L/U within 1e-14)
  and keeps this change's edits: the `single_bit_rank1_hits` rename with its alias, and the multi-bit
  fallback scenario dropped — a Hamming distance ≥ 2 is now "Multi-Bit Transition via Path Union".
- `specs/pulsim-sparse-lu/spec.md`: the MODIFIED header "Path-Based Partial Refactorisation" named
  no base requirement; it now names the base requirement "Path-Based Partial Refactor with
  Pivot-Fault Detection". Its body is unchanged. Note the two texts disagree on the pivot threshold
  (base: `pivot_tol_fail` 0.1 × column max; this delta: `PIVOT_THRESH = 1e-3`); the code uses
  `PIVOT_THRESH = Real{1e-3}` (`core/include/pulsim/sparse/pulsim_lu_solver.hpp:699`), so this
  delta's text is the one that matches. The base requirement's scenarios "Repeated identical
  change-set reuses the cached path" and "`analyze` invalidates the path cache" are not carried by
  this delta's replacement text; whether to keep them is open for the implementer of this change.

A dry-run `openspec archive` of this change on a copy of `openspec/` applied cleanly after the edit.

## Task 6.2 (comparative Monte Carlo benchmark) is not done (the owner, 2026-12-01)
The change shipped in v1.4.0 (PR #40, merged 2026-05-25) and has been in use since. The
benchmark was a performance comparison, marked DEFERRED from the start, with no script in the
repository behind the README's ~3.4x. Correctness of the path-aware code is covered by the tests
that shipped with it: `core/tests/layer4/test_pwl_cache_rank1.cpp`,
`core/tests/layer4/test_pwl_cache_parametric.cpp`, `core/tests/layer0/test_pulsim_lu_solver.cpp`,
`core/tests/benchmarks/test_bench_multi_bit_rank1.cpp`,
`core/tests/benchmarks/test_bench_parametric_sweep.cpp` and `python/tests/test_sweep_path_aware.py`
(`python/tests/test_refactor_parametric.py`, named in task 5.4, is not in the tree).
Correction to the reason as first stated (the old path is gone): the legacy
`pulsim.sweep.monte_carlo` still exists (`python/pulsim/sweep.py:559`), so the comparison could
still be run; the strike rests on the shipped state and the tests above, not on that.
Reverse: write the benchmark script against `monte_carlo` and `monte_carlo_path_aware`.

