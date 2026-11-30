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
