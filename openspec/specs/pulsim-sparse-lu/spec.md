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

`PulsimSparseLuSolver::partial_refactor(new_M, changed_cols)` SHALL
implement path-based partial refactorization on top of the cached
elimination tree (Dinkelbach et al., *Energies* 14:7989, 2021, §3).
The method SHALL maintain a lazy union of all changed column indices
seen since the last `analyze()` and re-run path computation only
when the union grows. When a perturbation forces a would-be pivot
below `pivot_tol_fail` (default 0.1 × column max magnitude), the
method SHALL invalidate the path cache and return `false`. The
resulting L and U values MUST match a fresh full `factorize(new_M)`
within tolerance 1e-14 when no pivot fault occurs.

#### Scenario: Single-bit perturbation produces bit-identical L+U vs full factor

- **GIVEN** a factored matrix M1 (analyze + factorize succeeded)
- **WHEN** `partial_refactor(M2, changed_cols)` is called with M2
  differing from M1 only in the values of `changed_cols`'s columns
- **AND** `factorize(M2)` is called on an independent reference
  solver
- **THEN** the two L matrices match element-wise within tolerance 1e-14
- **AND** the two U matrices match element-wise within tolerance 1e-14

#### Scenario: Repeated identical change-set reuses the cached path

- **GIVEN** a `PulsimSparseLuSolver` that has analyzed + factorized
- **WHEN** `partial_refactor(M', changed_cols)` is called 3 times in
  sequence with identical `changed_cols`
- **THEN** the first call computes the path (cache miss)
- **AND** the second and third calls reuse the cached path
  (verifiable via the `path_compute_count()` diagnostic accessor)

#### Scenario: Pivot fault returns false and invalidates cache

- **GIVEN** a `PulsimSparseLuSolver` with a non-empty path cache
- **WHEN** `partial_refactor(M', changed_cols)` is called with a
  perturbation that forces a pivot below `pivot_tol_fail`
- **THEN** the method returns `false`
- **AND** the internal lazy-union of varying columns is cleared
- **AND** a subsequent `factorize(M')` succeeds normally

#### Scenario: `analyze` invalidates the path cache

- **GIVEN** a `PulsimSparseLuSolver` with a non-empty path cache
  (≥ 1 successful `partial_refactor`)
- **WHEN** `analyze(M_new)` is called (e.g. due to topology change)
- **THEN** the path cache is cleared
- **AND** the next `partial_refactor` re-computes the path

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

