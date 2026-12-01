# pulsim-sparse-lu Specification

## Purpose
TBD - created by archiving change replace-klu-with-pulsim-sparse-lu. Update Purpose after archive.
## Requirements
### Requirement: In-House Sparse LU Solver

Pulsim SHALL provide a `pulsim::sparse::PulsimSparseLuSolver` class
implementing the `pulsim::sparse::DirectSolver` interface, with NO
external sparse-LU dependency (neither SuiteSparse KLU nor
Eigen::SparseLU). The implementation SHALL use `Eigen::SparseMatrix`
only as a passive matrix container; ordering, symbolic analysis,
numeric factorization, triangular solve, and partial refactorization
SHALL all be implemented in C++23 from scratch in Pulsim's source.

#### Scenario: PulsimSparseLuSolver is the default for Backend::Auto

- **WHEN** `make_default_solver(n, Backend::Auto)` is called for any
  `n >= 1`
- **THEN** the returned solver is a `PulsimSparseLuSolver` instance
- **AND** `analyze + factorize + solve` produces results matching
  `Eigen::SparseLU` (via the existing `SparseLuSolver` reference)
  within tolerance 1e-12 on the SPD 3x3 + buck-like 8x8 unit-test
  fixtures

#### Scenario: Backend::Pulsim explicit hint

- **WHEN** `make_default_solver(n, Backend::Pulsim)` is called for
  any `n >= 1`
- **THEN** the returned solver is a `PulsimSparseLuSolver` instance

#### Scenario: Backend::Eigen explicit hint returns the reference

- **WHEN** `make_default_solver(n, Backend::Eigen)` is called
- **THEN** the returned solver is a `SparseLuSolver` instance
  (the Eigen-based reference, retained for parity testing)

### Requirement: Fill-Reducing Column Ordering

`PulsimSparseLuSolver::analyze(M)` SHALL apply a fill-reducing column
permutation to `M` before symbolic factorization. The MVP
implementation SHALL use Reverse Cuthill-McKee (RCM, George 1971).
Production-quality fill-reducing orderings (COLAMD, AMD) are
explicitly OUT OF SCOPE of this change and tracked as follow-ups.

#### Scenario: RCM ordering produces a non-trivial permutation

- **GIVEN** a buck-like 8x8 asymmetric MNA matrix
- **WHEN** `analyze(M)` is called
- **THEN** the internal column permutation differs from the identity
  permutation (`Pcol[k] != k` for at least one k)
- **AND** the fill-in count is within ±50% of `Eigen::SparseLU`'s
  COLAMD-based fill on the same matrix

### Requirement: Gilbert-Peierls Left-Looking Factorization with Partial Pivoting

`PulsimSparseLuSolver::factorize(M)` SHALL implement the
left-looking Gilbert-Peierls algorithm (Gilbert & Peierls, *SIAM J.
Sci. Stat. Comput.* 9, 1988) with column-by-column partial pivoting.
The factor SHALL satisfy `L * U == Prow · M · Pcol^T` within
tolerance 1e-12. The factorization SHALL detect numerical
singularity (zero pivot after partial pivoting) and return `false`
without throwing.

#### Scenario: Factorization identity holds

- **GIVEN** an SPD 3x3 or buck-like 8x8 reference matrix M
- **WHEN** `analyze(M)` then `factorize(M)` are called
- **THEN** assembling `L * U` and comparing against
  `Prow · M · Pcol^T` shows max element-wise error ≤ 1e-12

#### Scenario: Numerical singularity returns false

- **WHEN** `factorize(M)` is called on a matrix with a structurally
  singular column (e.g. all-zero column)
- **THEN** the method returns `false`
- **AND** does NOT throw

#### Scenario: Partial pivoting rescues a zero diagonal

- **GIVEN** a matrix M whose first diagonal entry is 0 but whose
  first column has a non-zero entry below the diagonal
- **WHEN** `factorize(M)` is called
- **THEN** partial pivoting swaps in the non-zero row
- **AND** factorization succeeds

### Requirement: Triangular Solve

`PulsimSparseLuSolver::solve(b, x)` SHALL perform forward
substitution on L then back substitution on U, applying the row and
column permutations from `factorize`. The result x MUST match
`Eigen::SparseLU`'s solution (via `SparseLuSolver`) within tolerance
1e-12 on the SPD 3x3 + buck-like 8x8 fixtures.

#### Scenario: Solve matches Eigen reference

- **GIVEN** a matrix M and RHS vector b
- **WHEN** `analyze(M) + factorize(M) + solve(b, x)` is called on
  `PulsimSparseLuSolver`
- **AND** the same sequence is run on a reference `SparseLuSolver`
- **THEN** both `x` vectors match element-wise within tolerance 1e-12

#### Scenario: Solve before factorize throws

- **WHEN** `solve(b, x)` is called on a freshly-constructed
  `PulsimSparseLuSolver` (before `factorize`)
- **THEN** `std::logic_error` is raised with a message naming the
  missing prerequisite

### Requirement: Path-Based Partial Refactor with Pivot-Fault Detection

The solver SHALL implement path-based partial refactorisation in
`partial_refactor(new_M, changed_cols)` following
Chan/Brandwajn/Tinney 1986 + Dinkelbach 2021. For each column
$c$ in `changed_cols`, the method SHALL walk the elimination-tree
parent chain from $c$ to its root, deduplicate across all
changed-column paths via an `in_path` bitmap, and re-eliminate
the resulting union of columns in ascending permuted order.

The L+U values along the path SHALL be updated in-place at the
existing CSC storage slots (no re-allocation; pattern is
assumed unchanged — sparsity-pattern invariance under value
changes per the SMPS MNA stamping rules).

A KLU-style threshold pivot check (`PIVOT_THRESH = 10^{-3}`)
SHALL apply to each path column. On pivot fault for any path
column, the method SHALL invalidate the path cache (via
`invalidate_path_cache_()`) and SHALL return `false`. Callers
that receive `false` SHALL fall back to full `factorize()`.

A lazy `varying_set_` SHALL accumulate every `changed_cols`
column ever seen across the lifetime of the solver. The
`compute_path_()` step SHALL only re-run when `varying_set_`
grows or when `path_valid_` is `false`. Repeated calls with the
same `changed_cols` SHALL reuse the cached path.

The method SHALL handle `changed_cols.empty()` as a no-op
returning `true` (no path computation, no L+U update).

#### Scenario: Single-column flip preserves v1.3.0 behaviour
- **GIVEN** a factorised matrix and `changed_cols = {c}`
  representing a single switch-bit flip
- **WHEN** `partial_refactor(new_M, {c})` is called
- **THEN** the returned status is `true` (assuming the
  pivot-threshold check passes — empirically true with zero
  fallbacks across the captured rank1 microbench)
- **AND** subsequent `solve(b, x)` matches fresh-factorise
  within $10^{-12}$
- **AND** `rank1_hits` increments by 1

#### Scenario: Multi-column changed_cols handled via path union
- **GIVEN** a factorised matrix and `changed_cols = {c_1, c_2}`
  where $|\mathrm{path}(c_1) \cup \mathrm{path}(c_2)| / n \le 0.6$
- **WHEN** `partial_refactor(new_M, {c_1, c_2})` is called
- **THEN** the returned status is `true`
- **AND** the union of `path(c_1)` and `path(c_2)` columns is
  re-eliminated exactly once each (no double-work via the
  `in_path` bitmap)
- **AND** subsequent `solve(b, x)` matches fresh-factorise
  within $10^{-10}$
- **AND** the multi-bit hit counter (per Part A of the
  proposal) increments by 1

#### Scenario: Pivot fault propagates fallback signal
- **GIVEN** a factorised matrix and `changed_cols = {c}` where
  the resulting new column produces $|x[k]| <
  \mathrm{PIVOT\_THRESH} \cdot \max_{i \ge k}|x[i]|$ for some
  path column $k$
- **WHEN** `partial_refactor(new_M, {c})` is called
- **THEN** the returned status is `false`
- **AND** `path_valid_` becomes `false`
- **AND** `varying_set_` is cleared
- **AND** the caller is expected to call `factorize(new_M)` to
  rebuild

### Requirement: Complex Scalar Specialization

The `PulsimSparseLuSolver` class SHALL be templated on a `Scalar`
parameter that defaults to `Real` (= `double`) and SHALL be
explicitly instantiable for `std::complex<Real>`. The full
DirectSolver lifecycle — `analyze`, `factorize`, `solve`,
`partial_refactor`, `numeric_singular`, `supports_partial_refactor`
— SHALL operate correctly on complex matrices using the same
Gilbert-Peierls left-looking algorithm, RCM column ordering,
elimination tree, and path-based partial-refactor structures used
for the real-scalar case.

The pivot-threshold check SHALL use `std::abs(x[i])` (the natural
complex magnitude `sqrt(re² + im²)`) when `Scalar == std::complex<Real>`,
consistent with Demmel 1997 §3.4 / LAPACK ZGETRF threshold
pivoting conventions.

A convenience typedef
`using PulsimComplexSparseLuSolver = PulsimSparseLuSolver<std::complex<Real>>;`
SHALL be exposed at the public header level for AC-sweep call sites.

#### Scenario: Complex factorize-solve roundtrip
- **GIVEN** a Hermitian-positive-definite complex 3×3 matrix `M`
  and a complex right-hand side `b`
- **WHEN** `PulsimComplexSparseLuSolver` runs
  `analyze(M)` → `factorize(M)` → `solve(b, x)`
- **THEN** `||M·x - b||_∞ ≤ 1e-12` over both real and imaginary
  parts
- **AND** `numeric_singular()` returns `false`

#### Scenario: Asymmetric complex MNA factorise identity
- **GIVEN** an asymmetric complex matrix derived from the buck-like
  8×8 fixture as `M(jω) = j·ω·E + J` with `ω = 2π·1000 Hz`
  (`E` and `J` real-valued matrices populated by the existing
  test fixture)
- **WHEN** `analyze(M) + factorize(M)` runs
- **THEN** the identity `(L + I) · U == P_row · M · P_col` holds
  element-wise within `1e-12` complex magnitude tolerance
- **AND** the row + column permutations are valid bijections
  on `[0, n)`

#### Scenario: Real-scalar backward compatibility
- **GIVEN** existing code that uses the bare
  `PulsimSparseLuSolver` class name without a template argument
- **WHEN** the code compiles under the post-change header
- **THEN** the default `Scalar = Real` instantiation is selected
  and the call site behaves identically to the v1.3.0
  pre-template implementation
- **AND** no caller-facing API change is required

#### Scenario: Complex partial_refactor parity vs fresh-factorise
- **GIVEN** a complex MNA matrix `M(jω₁)` already factorised,
  then perturbed at a single column to form `M(jω₂)` (e.g.
  a single source-magnitude change)
- **WHEN** `partial_refactor(M(jω₂), {changed_col})` runs followed
  by `solve(b, x_partial)`
- **AND** a fresh `analyze + factorize` of `M(jω₂)` followed by
  `solve(b, x_fresh)` produces a reference
- **THEN** `||x_partial - x_fresh||_∞ ≤ 1e-10` (complex tolerance)
- **AND** the path-based update incurs no full re-factorisation
  (`rank1_hits == 1`, `full_refactor_hits == 0`)

### Requirement: No Third-Party LU in Production Paths

After this capability lands, the Pulsim kernel SHALL contain zero
calls to `Eigen::SparseLU::factorize` (or any equivalent third-
party LU factorisation entry point) in production code paths.
References to `Eigen::SparseLU` SHALL be confined to:

1. The `SparseLuSolver` class (selectable via `Backend::Eigen`),
   intentionally retained as the benchmark baseline for the IEEE
   TPEL methods paper's microbenchmark tables.
2. Test helpers (e.g. `eigen_reference_fill`) used for fill-pattern
   sanity comparison.
3. Microbenchmark fixtures (`test_bench_pwl_rank1.cpp`,
   `test_bench_ac_sweep.cpp`) that exercise `Backend::Eigen` as
   the comparison column.

Production code paths — the PWL state-space cache, the MNA AC
sweep, the DC operating-point solver — SHALL all use
`PulsimSparseLuSolver` (real or complex Scalar) by default.

#### Scenario: Repo grep confirms zero production Eigen-LU calls
- **WHEN** `rg "Eigen::SparseLU\b" core/include/pulsim core/src`
  is run from the repo root, excluding `core/include/pulsim/sparse/solver.hpp`
  (the `Backend::Eigen` fallback), `core/tests/`, and
  `core/include/pulsim/analysis/mna_sweep.hpp` comments
- **THEN** zero hits are produced
- **AND** the kernel build links no third-party LU runtime

#### Scenario: AC sweep call site uses in-house solver
- **GIVEN** `core/include/pulsim/analysis/mna_sweep.hpp`'s
  per-frequency factorisation block
- **WHEN** the source is grepped for the solver type
- **THEN** `PulsimComplexSparseLuSolver` appears as the
  declaration type
- **AND** `Eigen::SparseLU<` does NOT appear in any
  factorisation-call line

### Requirement: Multi-Column Path Union for partial_refactor

The solver SHALL accept arbitrary-length `changed_cols` in
`partial_refactor(new_M, changed_cols)` and SHALL compute the
union of the elimination-tree paths of all changed columns
before re-eliminating. The implementation MUST
deduplicate path columns (via the existing `in_path` bitmap
mechanism), MUST process path columns in ascending permuted-
column order, and MUST satisfy the same numerical-correctness
contract as the single-column case (solve parity vs fresh-
factorise within $10^{-10}$).

The per-column pivot-threshold check from v1.3.0
(`PIVOT_THRESH = 10^{-3}`) SHALL continue to apply unchanged on
each path column. If the check fails for any path column,
`partial_refactor` SHALL return false and the caller SHALL fall
back to full `factorize()`.

#### Scenario: Two-column changed_cols produces correct solve
- **GIVEN** a factorised matrix $M_1$ and a new matrix $M_2$
  differing from $M_1$ at exactly columns $c_1$ and $c_2$
- **WHEN** `partial_refactor(M_2, {c_1, c_2})` is called and
  returns `true`
- **AND** `solve(b, x_partial)` is called against the updated
  factor
- **AND** a fresh `factorize(M_2)` + `solve(b, x_fresh)` provides
  a reference
- **THEN** $\|x_{\mathrm{partial}} - x_{\mathrm{fresh}}\|_\infty
  \le 10^{-10}$
- **AND** the number of L+U entries re-computed equals the
  union of the etree paths of $c_1$ and $c_2$

#### Scenario: Three-column changed_cols path is monotone
- **GIVEN** the same matrix factorised
- **WHEN** `partial_refactor_count_path()` is called with
  `changed_cols = {c}` returning $L_1$
- **AND** then with `changed_cols = {c, c_2}` returning $L_2$
- **THEN** $L_2 \ge L_1$ (the union path is at least as long as
  the single-column path)
- **AND** $L_2 \le L_1 + L_{\mathrm{path}(c_2)}$ (path-union
  doesn't exceed sum of individual paths)

### Requirement: Fallback Gate via Path-Length Ratio

`PulsimSparseLuSolver` SHALL expose a query method
`partial_refactor_count_path(changed_cols)` returning the length
of the union path that `partial_refactor(new_M, changed_cols)`
would walk, **without executing the refactor**. Callers SHALL
use this to decide between path-based update and full
factorise via the `MAX_PATH_LENGTH_RATIO` constant (default
$0.6$, compile-time tunable).

When `path_length / n > MAX_PATH_LENGTH_RATIO`, the path-based
update would cost approximately the same as a fresh factorise,
so the caller SHALL prefer the fresh factorise to keep the
solver's numerical state simpler (no risk of accumulated
floating-point drift from multiple updates).

#### Scenario: Short path takes the fast path
- **GIVEN** a factorised matrix and `changed_cols = {c}` whose
  union-path length is $L < 0.6 \cdot n$
- **WHEN** `partial_refactor_count_path({c})` is called
- **THEN** the returned length is $L$
- **AND** the caller is signalled (by the ratio comparison) to
  proceed with `partial_refactor(new_M, {c})`

#### Scenario: Long path triggers fallback
- **GIVEN** a factorised matrix and `changed_cols = {c_1, c_2,
  c_3, c_4}` whose union-path length is $L > 0.6 \cdot n$
- **WHEN** `partial_refactor_count_path({c_1, c_2, c_3, c_4})`
  is called
- **THEN** the returned length is $L$
- **AND** the caller is signalled to call `factorize(new_M)`
  instead

