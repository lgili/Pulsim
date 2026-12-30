#pragma once

// =============================================================================
// Pulsim — Layer 4: PwlStateSpaceCache (the PLECS-killer)
// =============================================================================
//
// `pulsim-v2-pwl-state-space-cache` Phase 4.
//
// THE architectural pivot. For each switch combination Layer 1
// enumerates, pre-build the per-segment MNA matrix (Layer 3
// stampers + Layer 2 device models) and pre-factorise via Layer 0's
// DirectSolver. Per-step hot loop: hash-map lookup + triangular
// solve. NO assemble, NO factorize, NO Newton iteration per step.
//
// Expected speedup vs v1: 10-50× on PE workloads. This is THE
// architectural reason v2 will compete with PLECS.
//
// V0 scope: static-only circuits (Resistor + VoltageSource +
// Switch). Capacitor/Inductor (trapezoidal companion + history) and
// nonlinear devices (per-segment Newton) are V1+ extensions.

#include "pulsim/sim/error.hpp"   // SingularError
#include "pulsim/numeric/dense.hpp"
#include "pulsim/numeric/dictionary.hpp"
#include "pulsim/numeric/types.hpp"
#include "pulsim/events/islands.hpp"
#include "pulsim/pwl/assemble.hpp"
#include "pulsim/pwl/branch_structure.hpp"
#include "pulsim/pwl/device_pool.hpp"
#include "pulsim/pwl/row_names.hpp"
#include "pulsim/pwl/segment.hpp"
#include "pulsim/pwl/symbolic_plan.hpp"
#include "pulsim/sparse/matrix.hpp"
#include "pulsim/sparse/solver.hpp"
#include "pulsim/topology/enumerator.hpp"
#include "pulsim/topology/graph.hpp"
#include "pulsim/topology/switch_state.hpp"

#include <algorithm>
#include <memory>
#include <cmath>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdint>
#include <expected>
#include <format>
#include <numeric>
#include <array>
#include <limits>
#include <queue>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

namespace pulsim::pwl {

/// Telemetry counters for the rank-1 cache update path
/// (openspec/changes/archive/2026-05-24-add-pwl-rank1-update, extended by
/// openspec/changes/add-generalised-path-refactor Part A).
/// Monotonically incremented from inside
/// `PwlStateSpaceCache::solve_rank1`. Use
/// `PwlStateSpaceCache::metrics()` to snapshot.
///
/// * `rank1_hits`            — fast-path hits where the mask either did not
///                             change (b_constant refresh + triangular solve
///                             only) OR changed by exactly one bit AND the
///                             single-bit `partial_refactor` path engaged.
///                             v1.3.0 semantics preserved.
/// * `multi_bit_rank1_hits`  — (v1.4.0+) calls where the mask changed by ≥ 2
///                             bits AND the multi-bit path-union
///                             `partial_refactor` path engaged successfully.
///                             Previously these landed in `full_refactor_hits`
///                             (the v1.3.0 unconditional multi-bit fallback);
///                             v1.4.0 routes them through path-based update
///                             when the union path is short enough.
/// * `full_refactor_hits`    — fresh `factorize()` because the path-based
///                             update would be no cheaper than a full
///                             factorisation (`path_length / n >
///                             MAX_PATH_LENGTH_RATIO`), or the backend does
///                             not implement `partial_refactor`, or the
///                             first-encounter initial factor.
/// * `fallbacks`             — `partial_refactor` was attempted and returned
///                             `false` (numerical singularity / pivot fault
///                             in the path). Distinct from `full_refactor_hits`
///                             which is the "didn't even try" bucket.
///
/// Invariant per
/// `openspec/changes/add-generalised-path-refactor/specs/pwl-rank1-update`:
///     `rank1_hits + multi_bit_rank1_hits + full_refactor_hits + fallbacks
///      == total solve_rank1 calls`.
struct CacheMetrics {
    std::uint64_t rank1_hits            = 0;
    std::uint64_t multi_bit_rank1_hits  = 0;
    std::uint64_t full_refactor_hits    = 0;
    std::uint64_t fallbacks             = 0;

    // ---- v2.0 Phase 1 — LRU segment cache + event-dt solver ----
    // Invariant: `event_hits + event_refactors + event_builds ==
    // total solve_at calls with dt != primary dt`.
    std::uint64_t segment_evictions     = 0;  // lazy LRU evictions
    std::uint64_t event_hits            = 0;  // solve_at: same (mask, dt)
    std::uint64_t event_refactors       = 0;  // solve_at: dt changed,
                                              // in-place numeric refactor
    std::uint64_t event_builds          = 0;  // solve_at: fresh entry
    std::uint64_t event_evictions       = 0;  // solve_at: LRU evictions
                                              // under the byte budget

    // ---- update-linear-time-assembly tier 1 ----
    std::uint64_t structure_builds      = 0;  // sparse-structure (template)
                                              // builds of G/C/J, ≤ 1 per regime
    std::uint64_t symbolic_analyses     = 0;  // symbolic analyses run
                                              // (shared: ≤ 1 per regime)
    std::uint64_t symbolic_fallbacks    = 0;  // shared analysis refused
                                              // (pattern mismatch) → private
};

/// Result of `PwlStateSpaceCache::refactor_parametric` (v1.4.0,
/// `openspec/changes/add-generalised-path-refactor` Part B).
///
/// Per the spec invariant:
///   `path_refactor_hits + fallback_hits == masks_processed`.
///
/// * `masks_processed`     — total number of cached masks the call
///                           visited. For `Mode::AllActive` this is
///                           `segments_.size()` — i.e. the RESIDENT
///                           masks. Under a byte budget that is
///                           fewer than the masks the run has
///                           visited: an evicted mask is not
///                           refactored, it is rebuilt from the
///                           updated pool on its next solve, which
///                           is equally correct but does not show
///                           up in this count. For
///                           `Mode::CurrentOnly` it is at most 1 (the
///                           rank-1 sliding solver's current mask
///                           if rank-1 has been used).
/// * `path_refactor_hits`  — segments where `partial_refactor` was
///                           called AND returned `true`. The headline
///                           speedup bucket.
/// * `fallback_hits`       — segments where the path was either too
///                           long (`affected_cols/n > MAX_PATH_LENGTH_RATIO`),
///                           the backend doesn't support
///                           `partial_refactor`, or `partial_refactor`
///                           was attempted and returned `false`
///                           (pivot fault). In every case the
///                           segment was rebuilt via fresh
///                           `factorize(new_J)`.
/// * `wall_time_us`        — total wall-clock spent in the call
///                           (microseconds). Includes re-stamping +
///                           path-walks + factorizations.
struct ParametricRefactorResult {
    std::size_t masks_processed    = 0;
    std::size_t path_refactor_hits = 0;
    std::size_t fallback_hits      = 0;
    double      wall_time_us       = 0.0;
};

/// Selection mode for `PwlStateSpaceCache::refactor_parametric`.
///
/// `AllActive` (default) — process every cached `(mask, segment)`
/// entry. The right choice for sweep / Monte Carlo workloads where
/// downstream `simulate()` calls will visit multiple masks across
/// the transient.
///
/// `CurrentOnly` — process just the most-recent rank-1 sliding
/// solver's mask (if rank-1 has been used). Useful for hot-loop
/// parameter perturbations (e.g. a closed-loop control study that
/// trims one gain live) where the user knows only the active mask
/// matters. A no-op (returns `masks_processed == 0`) when the cache
/// has not been used via `solve_rank1`.
enum class ParametricRefactorMode {
    AllActive,
    CurrentOnly,
};

/// Single parameter update: which device (by `branch_id`, obtained
/// via `CircuitBuilder::branch_id_of(name)`) and its new value.
/// The pool's mutator dispatch (`update_resistor_R`,
/// `update_inductor_L`, `update_capacitor_C`,
/// `update_voltage_source_V`) is selected from the stored device
/// kind on the corresponding branch.
struct ParametricUpdate {
    Index branch_id;
    Real  new_value;
};

/// Structured error returned by the non-throwing `try_*` cache API
/// (Layer 4 V4 ergonomics, C++23). Lets tooling and the Python
/// frontend report singular-matrix failures with the offending mask
/// and dt attached, rather than parsing a string out of `what()`.
///
/// The throwing API (`build`, `lookup`) is unchanged and still
/// the canonical entry point — `try_*` is purely additive for
/// callers that prefer expected-style flow.
struct CacheError {
    enum class Kind {
        StructurallySingular,
        NumericallySingular,
        MaskNotBuilt,
    };
    Kind                       kind;
    topology::SwitchStateMask  mask;
    Real                       dt = Real{0};   // 0 for static-only

    /// Where the failure was localised, when it could be (v2.0
    /// Phase 1, audit finding `singular-errors-dont-name-the-node`).
    /// `detail` is a ready-to-append human sentence naming the node
    /// or device; empty when the failure could not be attributed.
    /// Structured so the Python frontend / GUI can highlight the
    /// element instead of parsing `what()`.
    Index                      failing_row = kInvalidIndex;
    std::string                detail;

    [[nodiscard]] std::string what() const {
        const char* k =
            kind == Kind::StructurallySingular ? "structurally singular"
          : kind == Kind::NumericallySingular  ? "numerically singular"
                                                : "no segment built";
        return std::format(
            "PwlStateSpaceCache: {} for mask {} (dt={}){}",
            k, mask.to_string(), dt, detail);
    }
};

class PwlStateSpaceCache {
public:
    /// v1.4.0: pool stored as a non-const reference so
    /// `refactor_parametric` can mutate it in place. All read paths
    /// remain unchanged; existing callers that pass a non-const
    /// `DevicePool` keep compiling. A `const DevicePool&` argument
    /// no longer binds — callers that need read-only safety should
    /// `std::cref(pool)` upstream, but in practice every Layer 1-9
    /// consumer passes a freshly built non-const pool.
    PwlStateSpaceCache(const topology::Graph& graph,
                        DevicePool& pool) noexcept
        : graph_{graph}, pool_{pool} {}

    /// Build all 2^N segments and pre-factorize each (V1 dt-aware).
    ///
    /// `dt > 0` enables dynamic-device stamping (Capacitor /
    /// Inductor trap companion). `dt = 0` (or the no-arg overload)
    /// skips dynamic devices and produces a V0-identical static
    /// build.
    ///
    /// Calling build(dt) twice with different dt CLEARs and
    /// rebuilds every factor (the matrix is dt-dependent).
    ///
    /// Time:   O(2^N · (assemble + analyze + factorize))
    /// Memory: O(2^N · (nnz(J) + nnz(L) + nnz(U)))
    void build(Real dt) {
        dt_ = dt;
        lazy_mode_ = false;
        bump_generation_();
        segments_.clear();
        event_entries_.clear();
        aux_event_entries_.clear();
        for (auto& t : aux_rich_entries_) t.clear();
        const Size num_switches = graph_.num_switches();
        for (auto mask :
             topology::enumerate_switch_states(num_switches)) {
            build_one_segment(mask);
        }
    }

    /// V0 backwards-compat overload — static-only build (dt = 0).
    /// Caps and Inductors are silently skipped.
    void build() { build(Real{0}); }

    /// Lazy build (Layer 4 V6). Stores dt but defers segment
    /// factorisation. Each `solve(mask, ...)` call builds the
    /// requested mask's factor the first time it's seen, then
    /// caches it. Useful when only a few of the 2^N possible
    /// switch states are visited (typical for fixed-duty PWM
    /// converters).
    void build_lazy(Real dt) {
        dt_ = dt;
        lazy_mode_ = true;
        bump_generation_();
        segments_.clear();
        event_entries_.clear();
        aux_event_entries_.clear();
        for (auto& t : aux_rich_entries_) t.clear();
    }

    /// Currently-built dt. Returns 0 for static-only builds.
    /// Layer 5's run_transient checks this against opts.dt and
    /// throws on mismatch.
    [[nodiscard]] Real dt() const noexcept { return dt_; }

    /// O(1) segment lookup. In eager mode, throws if the mask
    /// wasn't pre-built. In lazy mode (`build_lazy(dt)`), builds
    /// the segment on demand and caches it before returning.
    [[nodiscard]] const PwlSegment& lookup(
        const topology::SwitchStateMask& mask) const {
        auto r = try_lookup(mask);
        if (!r) {
            // Exception type carries meaning across the pybind
            // boundary (adversarial-review finding PY-2): a
            // SINGULAR matrix is a circuit problem and must stay a
            // RuntimeError — with lazy building it now surfaces on
            // first VISIT of the mask, mid-run, and out_of_range
            // would arrive in Python as a baffling IndexError.
            // out_of_range is reserved for the eager-mode
            // "mask not pre-built" bookkeeping case.
            if (r.error().kind == CacheError::Kind::MaskNotBuilt) {
                throw std::out_of_range(r.error().what());
            }
            throw SingularError(r.error().what());   // the two singular kinds
        }
        return **r;
    }

    /// Non-throwing companion to `lookup` (Layer 4 V4 ergonomics).
    /// Returns a pointer to the segment on success, or a
    /// `CacheError` carrying the offending mask + dt on failure.
    ///
    /// Lazy mode triggers a build on first access — if THAT
    /// build hits a singular matrix, the returned error reports
    /// the singularity kind directly.
    [[nodiscard]] std::expected<const PwlSegment*, CacheError>
    try_lookup(const topology::SwitchStateMask& mask) const {
        const auto it = segments_.find(mask);
        if (it != segments_.end()) {
            // LRU touch (v2.0 Phase 1) — mutable tick, no
            // structural mutation: outstanding references stay
            // valid across cache HITS. Skipped in eager mode, where
            // eviction can never fire, so the hot lookup does no
            // shared write at all there.
            if (lazy_mode_) {
                it->second.touch(
                    lru_clock_.fetch_add(
                        std::uint64_t{1},
                        std::memory_order_relaxed) + 1);
            }
            return &it->second;
        }
        if (lazy_mode_) {
            auto built =
                const_cast<PwlStateSpaceCache*>(this)
                    ->try_build_one_segment(mask);
            if (!built) {
                return std::unexpected(built.error());
            }
            return &segments_.find(mask)->second;
        }
        return std::unexpected(CacheError{
            .kind = CacheError::Kind::MaskNotBuilt,
            .mask = mask,
            .dt   = dt_,
        });
    }

    /// HOT LOOP entry point. Look up the segment for `mask` and
    /// solve `J · x = -(b_constant + b_extra)` via the cached
    /// factor. `b_extra` lets Layer 5 inject time-varying source
    /// values or history terms in V1; in V0 it's typically zero.
    ///
    /// Newton's convention is solve(J, -f, dx). For Layer 4's
    /// static-only V0 path the residual at convergence is
    /// f = J·x + b_total = 0, so the solution is x = -(L^-1 ·
    /// (U^-1 · b_total)) = solver.solve(-b_total). We compute that
    /// directly: rhs = -(b_constant + b_extra), then solve.
    /// update-fixed-step-loop-bookkeeping: changes whenever a segment
    /// may have moved or changed (build, lazy insert/eviction,
    /// parametric refactor). A caller that keeps a `const PwlSegment*`
    /// from `lookup` may reuse it while the generation is unchanged.
    [[nodiscard]] std::uint64_t generation() const noexcept {
        return generation_.load(std::memory_order_relaxed);
    }

    /// The LRU tick a lookup hit writes, for a caller that reuses a
    /// segment pointer instead of looking it up again.
    void touch_segment(const PwlSegment& seg) const noexcept {
        if (lazy_mode_) {
            seg.touch(lru_clock_.fetch_add(
                std::uint64_t{1}, std::memory_order_relaxed) + 1);
        }
    }

    /// `solve(mask, …)` on a segment the caller already looked up
    /// (same arithmetic; no LRU tick — the caller's lookup or
    /// `touch_segment` wrote it).
    void solve_segment(const PwlSegment& seg, const Vector& b_extra,
                       Vector& x) const {
        seg.solver->solve_neg_sum(seg.b_constant, b_extra, x);
    }

    void solve(const topology::SwitchStateMask& mask,
                const Vector& b_extra,
                Vector& x) const {
        const PwlSegment& seg = lookup(mask);
        // Fused rhs + row permutation (update-linear-time-assembly):
        // same arithmetic as `solve(-(b_constant + b_extra))`, on the
        // solver's thread-local workspace (review ZA-1).
        seg.solver->solve_neg_sum(seg.b_constant, b_extra, x);
    }

    /// The reduction's solves, refined in double-double (exact engine 8).
    /// A bus held to ground by 1 MΩ against 1 kS diodes gives G_aa a
    /// condition ~1e10 or more, and G_sa·G_aa⁻¹·G_as − G_ss then cancels
    /// node voltages of ~R_g·i down to the bus row (~1/R): plain double
    /// lost 0.55 of A's −100 /s bus entry with ten rectifier banks (bus
    /// 2e-4 V off at 0.1 ms, a diode predicate 3e-5 V off, a reversed
    /// diode kept ON for 4.6 µs). Every solve is refined with compensated
    /// residuals (fma + TwoSum, Dot2: as if in twice the working precision)
    /// and the solution kept as hi + lo; the products with G_sa are summed
    /// the same way and rounded once. A column whose refinement does not
    /// converge keeps its plain solve. The stamped G itself is rounded
    /// data: the result is accurate for that G, not for the netlist.
    /// A mode whose refined operators all lie within 1e-12 of the plain
    /// ones (relative to each row's largest entry) keeps the plain ones,
    /// bit for bit.
    /// `solve(r, x)` applies the plain G_aa⁻¹ (the sparse LU, or the general
    /// path's SVD inverse when G_aa has full rank there).
    template <class Solve>
    static void refine_schur_(const sparse::Matrix& Gaa, const sparse::Matrix& Gas,
                              const sparse::Matrix& Gsa, const sparse::Matrix& Gss,
                              const Vector& ba, const Vector& bs, Solve&& solve,
                              DenseMatrix& X, Vector& xb, DenseMatrix& Ginv,
                              DenseMatrix& S, Vector& Sb, DenseMatrix& GsaGinv,
                              DenseMatrix* X_lo = nullptr, Vector* xb_lo = nullptr,
                              DenseMatrix* Ginv_lo = nullptr) {
        const auto na = Gaa.rows();
        const auto ns = Gsa.rows();
        // s + c += a·b, product and sum both error-free
        const auto acc = [](Real& s, Real& c, Real a, Real b) {
            const Real p = a * b;
            const Real pe = std::fma(a, b, -p);
            const Real t = s + p;
            const Real bp = t - s;
            c += (s - (t - bp)) + (p - bp) + pe;
            s = t;
        };
        Vector s(na), c(na), rho(na), d;
        // x = G_aa⁻¹·r as hi + lo, starting from the plain solve in hi
        const auto refine = [&](const Vector& r, Vector& hi, Vector& lo) {
            lo.setZero(na);
            const Vector plain = hi;
            bool converged = false;
            Real last = std::numeric_limits<Real>::infinity();
            for (int it = 0; it < 10; ++it) {
                s = r;
                c.setZero();
                for (Eigen::Index k = 0; k < Gaa.outerSize(); ++k) {
                    for (sparse::Matrix::InnerIterator e(Gaa, k); e; ++e) {
                        acc(s[e.row()], c[e.row()], -e.value(), hi[k]);
                        acc(s[e.row()], c[e.row()], -e.value(), lo[k]);
                    }
                }
                rho = s + c;
                solve(rho, d);
                const Real dn = d.cwiseAbs().maxCoeff();
                if (!(dn < Real{0.5} * last)) break;   // stalled: keep what we have
                // a second, smaller correction shows the iteration contracts
                if (it > 0) converged = true;
                last = dn;
                for (Eigen::Index i = 0; i < na; ++i) {  // (hi, lo) += d
                    const Real t = hi[i] + d[i];
                    const Real bp = t - hi[i];
                    const Real e = (hi[i] - (t - bp)) + (d[i] - bp) + lo[i];
                    hi[i] = t + e;
                    lo[i] = e - (hi[i] - t);
                }
                constexpr Real u = std::numeric_limits<Real>::epsilon();
                if (!(dn > Real{4} * u * u * hi.cwiseAbs().maxCoeff())) {
                    converged = true;
                    break;
                }
            }
            if (!converged) {   // never trade the plain column for a non-contracting one
                hi = plain;
                lo.setZero(na);
            }
        };
        const DenseMatrix Gss_d = DenseMatrix(Gss);
        Vector ps(ns), pc(ns);
        // out += G_sa·(hi + lo), summed error-free, rounded once
        const auto product = [&](const Vector& hi, const Vector& lo, Vector& out) {
            ps = out;
            pc.setZero();
            for (Eigen::Index k = 0; k < Gsa.outerSize(); ++k) {
                for (sparse::Matrix::InnerIterator e(Gsa, k); e; ++e) {
                    acc(ps[e.row()], pc[e.row()], e.value(), hi[k]);
                    acc(ps[e.row()], pc[e.row()], e.value(), lo[k]);
                }
            }
            out = ps + pc;
        };
        DenseMatrix Xr(na, X.cols()), Gr(na, na), Sr(ns, S.cols()), Pr(ns, na);
        // what the rounding to one double drops (refined − rounded), for the row maps
        DenseMatrix Xl(na, X.cols()), Gl(na, na);
        Vector xbr, Sbr, hi, lo, col, r;
        for (Eigen::Index j = 0; j < X.cols(); ++j) {
            r.setZero(na);
            for (sparse::Matrix::InnerIterator e(Gas, j); e; ++e) r[e.row()] = e.value();
            hi = X.col(j);
            refine(r, hi, lo);
            Xr.col(j) = hi + lo;
            Xl.col(j) = (hi - Xr.col(j)) + lo;
            col = -Gss_d.col(j);
            product(hi, lo, col);
            Sr.col(j) = col;
        }
        hi = xb;
        refine(ba, hi, lo);
        xbr = hi + lo;
        const Vector xbl = (hi - xbr) + lo;
        Sbr = -bs;
        product(hi, lo, Sbr);
        for (Eigen::Index j = 0; j < na; ++j) {
            r.setZero(na);
            r[j] = Real{1};
            hi = Ginv.col(j);
            refine(r, hi, lo);
            Gr.col(j) = hi + lo;
            Gl.col(j) = (hi - Gr.col(j)) + lo;
            col.setZero(ns);
            product(hi, lo, col);
            Pr.col(j) = col;
        }
        // the plain operators stay unless some row moved past 1e-12 of its scale
        const auto moved = [](const auto& a, const auto& b) {
            for (Eigen::Index i = 0; i < a.rows(); ++i) {
                const Real sc = b.row(i).cwiseAbs().maxCoeff();
                if ((a.row(i) - b.row(i)).cwiseAbs().maxCoeff() > Real{1e-12} * sc) return true;
            }
            return false;
        };
        if (!(moved(S, Sr) || moved(Sb, Sbr) || moved(GsaGinv, Pr) || moved(X, Xr)
              || moved(xb, xbr) || moved(Ginv, Gr))) {
            // The operators keep their bits, but a row of the recovery map can still lose
            // digits when it is summed: x_a = G_aa⁻¹·r amplifies the map's rounding by up to
            // Skeel's κ = ‖ |G_aa⁻¹|·|G_aa| ‖∞ (an inductor cut-set held by g_off: κ ~ g_on/g_off
            // = 1e12, a +2 mA bias on a 1 kS diode's current). Where κ·u passes the 1e-12 the
            // test above ignores, the low parts (exact − kept plain value) go to the rows.
            if (X_lo == nullptr) return;
            Vector gsum = Vector::Zero(na);
            for (Eigen::Index k = 0; k < Gaa.outerSize(); ++k)
                for (sparse::Matrix::InnerIterator e(Gaa, k); e; ++e)
                    gsum[e.row()] += std::abs(e.value());
            const Real kappa = (Ginv.cwiseAbs() * gsum).maxCoeff();
            if (!(kappa * std::numeric_limits<Real>::epsilon() > Real{1e-12})) return;
            *X_lo = (Xr - X) + Xl;
            if (xb_lo != nullptr) *xb_lo = (xbr - xb) + xbl;
            if (Ginv_lo != nullptr) *Ginv_lo = (Gr - Ginv) + Gl;
            return;
        }
        if (X_lo != nullptr) *X_lo = std::move(Xl);
        if (xb_lo != nullptr) *xb_lo = xbl;
        if (Ginv_lo != nullptr) *Ginv_lo = std::move(Gl);
        X = std::move(Xr);
        xb = std::move(xbr);
        Ginv = std::move(Gr);
        S = std::move(Sr);
        Sb = std::move(Sbr);
        GsaGinv = std::move(Pr);
    }

    /// exact − `plain` of the product (A + A_lo)·(B + B_lo) (the lo·lo term left out), each
    /// entry summed error-free (fma + TwoSum): the low part of a recovery map whose high part
    /// `plain` keeps the bits it always had. A null low factor is zero.
    static DenseMatrix product_lo_(const DenseMatrix& A, const DenseMatrix* A_lo,
                                   const DenseMatrix& B, const DenseMatrix* B_lo,
                                   const DenseMatrix& plain) {
        DenseMatrix out(plain.rows(), plain.cols());
        const auto acc = [](Real& s, Real& c, Real a, Real b) {
            const Real p = a * b;
            const Real pe = std::fma(a, b, -p);
            const Real t = s + p;
            const Real bp = t - s;
            c += (s - (t - bp)) + (p - bp) + pe;
            s = t;
        };
        // per row of A only its non-zeros are visited (T and the scatters are sparse)
        Vector s(out.cols()), c(out.cols());
        for (Eigen::Index i = 0; i < out.rows(); ++i) {
            s.setZero();
            c.setZero();
            for (Eigen::Index k = 0; k < A.cols(); ++k) {
                const Real a = A(i, k);
                const Real al = A_lo != nullptr ? (*A_lo)(i, k) : Real{0};
                if (a == Real{0} && al == Real{0}) continue;
                for (Eigen::Index j = 0; j < out.cols(); ++j) {
                    const Real b = B(k, j);
                    if (a != Real{0} && b != Real{0}) acc(s[j], c[j], a, b);
                    if (al != Real{0} && b != Real{0}) acc(s[j], c[j], al, b);
                    if (B_lo != nullptr && a != Real{0} && (*B_lo)(k, j) != Real{0})
                        acc(s[j], c[j], a, (*B_lo)(k, j));
                }
            }
            for (Eigen::Index j = 0; j < out.cols(); ++j) out(i, j) = (s[j] - plain(i, j)) + c[j];
        }
        return out;
    }

    // -------------------------------------------------------------
    // DSED bridge — continuous-time LTI state-space extraction
    // (notes/DSED_BRIDGE_DESIGN.md — currently a stub; implementation
    // is Phase 5.1 of the bridge work).
    // -------------------------------------------------------------

    /// Result of `compute_lti_state_space(mask)` — the per-mask
    /// continuous-time state-space `dx_state/dt = A · x_state + b`.
    ///
    /// For use by ``pulsim.dsed.PEDSimulatorAuto`` (and the Python
    /// adapter in ``python/pulsim/dsed/_builder_bridge.py``).
    ///
    /// The state vector convention is
    /// `x_state = [v_C_1, ..., v_C_nc, i_L_1, ..., i_L_nl]` —
    /// `state_row_indices[i]` gives the FULL-MNA row where state `i`
    /// lives, and `state_is_cap[i]` discriminates caps from inductors.
    ///
    /// **Time-varying source overlay (Phase 5.2 / Bridge.6):**
    /// ``b_projection`` is the linear map from full-MNA `b` to the
    /// reduced state-space `b` (i.e. `b_state(t) = b_constant +
    /// b_projection · b_extra_mna(t)`). The Python adapter uses this
    /// to overlay sine / PWM / pulse source values per PED step,
    /// matching ``run_transient``'s b_extra pipeline.
    struct ContinuousLTI {
        DenseMatrix A;                         // n_state × n_state
        Vector b_constant;                      // n_state — DC sources
        std::vector<Index> state_row_indices;   // MNA row of each state
        std::vector<bool> state_is_cap;          // True=cap, False=inductor
        DenseMatrix b_projection;               // n_state × n_mna
                                                // Linear projection from
                                                // full-MNA b to state b

        // -------------------------------------------------------------
        // v2.0 Phase 3 — the ALGEBRAIC RECOVERY MAP.
        //
        // The reduction eliminates every non-state unknown: node
        // voltages, source currents. Until now they were simply
        // GONE — `result.v('sw_node')`, the most-probed waveform in
        // power electronics, was unrecoverable from a DSED run, and
        // a diode event predicate (which needs v_D across two nodes)
        // had nothing to read. Yet the elimination itself computes
        // the map: `x_a = -G_aa^{-1}(G_as·x_s + b_a)` — this exports
        // what Step 6 was already solving for and then discarding.
        //
        // For a reduced state x_s and full-MNA extra sources
        // b_extra(t) (original coordinates, zero when none):
        //
        //   x_full = recover_from_state · x_s
        //          + recover_const
        //          + recover_from_b · b_extra(t)
        //
        // x_full is the ORIGINAL full-MNA vector — the floating-cap
        // congruence transform T is already folded in — so
        // x_full[i] for i < num_nodes is node i's voltage, verbatim.
        // -------------------------------------------------------------
        DenseMatrix recover_from_state;         // n_mna × n_state
        Vector recover_const;                   // n_mna
        DenseMatrix recover_from_b;             // n_mna × n_mna
        // Mass of each state (C of a cap, L of an inductor): the
        // energy-coordinate scale √m of dsed's exact propagator.
        std::vector<Real> state_mass;
        // Dependent states (add-exact-propagator-strategy DECISIONS,
        // dependent states): a mode whose G_aa is singular (a capacitor
        // loop, an inductor cut-set) holds the states on K·x = k. The
        // flow keeps a consistent state consistent; an inconsistent one
        // is projected at mode entry, weighted by the energy matrix E
        // (C on the capacitor block, L with its mutual terms on the
        // inductor block). K, k empty (0 rows) when the mode has no
        // constraint; E then only with coupled windings (the jump
        // records' weight). `constraint_devices` names the algebraic rows that
        // carry it, `state_labels` every state (for the impulse record).
        DenseMatrix constraint_K;               // d × n_state
        Vector constraint_k;                    // d
        DenseMatrix energy_weight;              // n_state × n_state
        std::vector<std::string> constraint_devices;
        std::vector<std::string> state_labels;
        // The low parts of the recovery map of a mode whose reduction had to be refined
        // (refine_schur_ replaced its operators) or whose map sum can lose digits (Skeel's
        // κ of G_aa past 1e-12/u): the map is (recover_* + recover_*_lo), each sum rounded
        // once by the reader (dsed's stored rows). A cut-set held only by g_off (two
        // inductors in series through an ON diode) has map entries of 1/g_off whose
        // rounding, times g_on, was 2 mA of a 20 A diode current (psfb_full_bridge_zvs).
        // Empty for every other mode.
        DenseMatrix recover_from_state_lo{};
        Vector recover_const_lo{};
        DenseMatrix recover_from_b_lo{};
    };

    /// The device names of an MNA row for a re-initialisation record, as the
    /// fixed engine's ReinitRecord names them: a node row by its
    /// capacitors ("C1"; "C1, C3" when several share it), a branch-current
    /// row by its inductor, source or branch-form switch; else row_label.
    [[nodiscard]] std::string record_label_(Index r) const {
        std::string caps;
        for (Index b = 0; b < graph_.num_branches(); ++b) {
            const auto& br = graph_.branch(b);
            if (!pool_.is_registered(b)) continue;
            const auto k = pool_.kind_of(b);
            if (r < graph_.num_nodes()) {
                if (k == DevicePool::StoredKind::Capacitor && (br.from == r || br.to == r))
                    caps += (caps.empty() ? "" : ", ") + std::string(graph_.branch_name(b));
                continue;
            }
            const bool owns =
                (pool_.is_inductor(b) && pool_.branch_var_id_for_inductor(b, graph_) == r) ||
                (pool_.is_voltage_source(b) && pool_.branch_var_id_for_source(b, graph_) == r) ||
                (pool_.is_branch_form(b) && pool_.branch_var_id_for_switch(b, graph_) == r);
            if (owns) return std::string(graph_.branch_name(b));
        }
        return caps.empty() ? row_label(graph_, pool_, r) : caps;
    }

    /// Extract continuous-time `(A, b)` for the given switch mask.
    ///
    /// v2.0 Phase 1: uses the assembler's EXACT (G, C, b) split —
    ///   1. `assemble_segment_split` → G_static, C (1/dt coeffs), b
    ///   2. the mass matrix is applied analytically in Step 7
    ///      (per-row 1/C and -1/L), replacing the two-assembly
    ///      finite-difference recovery of
    ///      ``notes/DSED_BRIDGE_DESIGN.md`` §2
    ///   4. Identify state rows via `pool.kind_of` + `branch_var_id_for_inductor`
    ///   5. Schur-complement the algebraic vars out → dense `A, b`
    ///
    /// **STATUS:** stub — throws `std::logic_error` until Phase 5.1
    /// of the bridge work lands. The pybind11 binding is wired so
    /// callers (Python `CircuitBuilderAdapter`) can catch the error
    /// and emit a clear `NotImplementedError` upstream.
    ///
    /// **Restrictions when implemented:**
    /// * LTI circuits only — nonlinear devices (diodes, MOSFETs,
    ///   IGBTs, saturable inductors) require per-operating-point
    ///   linearization not modeled by the PED engine.
    ///
    ///   This used to claim that calling it on a nonlinear
    ///   topology "will throw". It does not, and never did. The
    ///   state scan below is gated on
    ///   `branch.kind != PassiveLinear`, so a nonlinear branch is
    ///   SKIPPED rather than rejected: extraction succeeds and
    ///   returns the state space of the circuit with the device
    ///   DELETED (its branch row keeps only assemble's 1e-12
    ///   G_min). Compare the coupled-inductor case below, which
    ///   does refuse loudly and by name. The real refusal for
    ///   nonlinear circuits is a Python-side structural guard in
    ///   `_dsed_dispatch.py`; the same false claim was repeated in
    ///   `dsed/_builder_bridge.py` and `notes/DSED_BRIDGE_DESIGN.md`
    ///   and has been corrected in both.
    /// * `h_a`, `h_b` are legacy recovery step sizes, retained for
    ///   API compatibility only — the exact split (v2.0 Phase 1)
    ///   ignores them.
    /// add-exact-propagator-strategy 7.1: |k| = 1 (the inductance matrix
    /// not positive definite) is refused by name: the coupled windings
    /// (k != 0), joined by '+'.
    [[noreturn]] void throw_coupling_not_pd_() const {
        // the pairs with |k| = 1 to rounding when there are any (a group of three or more
        // windings can be singular with every pair below 1: then every coupled winding)
        std::string names;
        for (const bool unit_only : {true, false}) {
            for (const auto& tc : pool_.transformer_couplings()) {
                const Real M = models::TwoWindingTransformer::mutual_inductance(tc.params);
                if (M == Real{0}) continue;
                if (unit_only && std::abs(M) < (Real{1} - Real{1e-9}) * std::sqrt(tc.params.L_p * tc.params.L_s))
                    continue;
                for (const Index b : {tc.primary_branch_id, tc.secondary_branch_id}) {
                    if (!names.empty()) names += "+";
                    names += std::string(graph_.branch_name(b));
                }
            }
            if (!names.empty()) break;
        }
        throw UnsupportedError(
            "dsed", "extraction", names, "InductorCoupling",
            "compute_lti_state_space: the coupled-inductor matrix of " + names
            + " is not positive definite (|k| >= 1 on a transformer / "
            "coupled-inductor pair): the winding currents are not "
            "independent states.");
    }

    /// The general reduction's null directions of G_aa that no state enters: equations
    /// w with wᵀ·[G_aa G_as] = 0, or unknowns n with [G_aa; G_sa]·n = 0. Either makes the
    /// pencil sM + G singular for every s (M vanishes off the state block): a loop of
    /// voltage sources or a cut-set of current sources whose values contradict (no
    /// solution), or whose currents / voltages nothing fixes (none unique). The H test
    /// before it misses this when the SVD's rounding on those exact zeros is all that sets
    /// H's scale (a VCVS across its own 1 V controlling source ran at v = 0.233 V and
    /// 1.6e16 A). The rank on the equilibrated block, by G_aa's own cut. Refused by name, as
    /// the index > 2 refusal it refines (same type and "G_aa is singular", so a settle that
    /// arbitrates that refusal still does). u = Tᵀb.
    /// A floating node group whose ties fall under G_aa's SVD cut: its common mode lands in the
    /// null space N, and the reduction turns the ties' KCL sum into a state constraint (the
    /// capacitor it touches frozen at 0 V, the group at −1e10 V) or, behind two capacitor ties,
    /// into a fake capacitor loop (v(c) + v(d) = 0) that passes every test after it. Refused by
    /// name when the group's common mode lies in span(N) (fix-weakly-tied-floating-group).
    void refuse_weak_group_(const topology::SwitchStateMask& mask, const DenseMatrix& Gaa,
                            const DenseMatrix& N, const std::vector<Index>& arows) const {
        constexpr Real kWeak = Real{1e-6};   // dsed's tie rule (builder_adapter, DECISIONS #30)
        const Index nn = graph_.num_nodes();
        for (const auto& isl : events::find_islands(graph_, pool_, mask, kWeak)) {
            Vector e = Vector::Zero(N.rows());
            for (Index i = 0; i < N.rows(); ++i) {
                const Index r = arows[static_cast<Size>(i)];
                // a node reached only through inductors / current sources is a null row of
                // its own (a legitimate null direction): only the rows the conductances
                // enter carry the group's shift (review C1)
                if (r < nn && isl.in[static_cast<std::size_t>(r)] && Gaa.row(i).cwiseAbs().maxCoeff() > Real{0})
                    e[i] = Real{1};
            }
            if (e.sum() == Real{0}) continue;
            // mostly in span(N): the null direction departs from a uniform shift by about
            // g_b / (the group's weakest internal link), 2e-3 behind a 100 kOhm link (review F1)
            const Vector c = N.colPivHouseholderQr().solve(e);
            if (!((N * c - e).norm() <= Real{0.5} * e.norm())) continue;
            const auto w = events::weak_group_of(graph_, pool_, mask, isl, kWeak);
            if (!(w.ratio > Real{0})) continue;
            // the H test's type and words: the exact engine's island refusal (DECISIONS #27)
            // takes it where the circuit has port islands, the extraction refusal elsewhere
            const auto& lead = graph_.node(w.nodes.front()).name;   // the H test's "at node X:" form
            throw SingularError(
                "compute_lti_state_space: algebraic block G_aa is numerically singular at node "
                + (lead.empty() ? "n" + std::to_string(w.nodes.front()) : std::string(lead))
                + ": a floating node group (switch mask " + mask.to_string() + "): "
                + events::describe_weak_group(graph_, w)
                + ", below the rank cut of this reduction (the ties' share of the group's "
                "equations is under its round-off), so the exact engine cannot fix the group's "
                "potential. Raise g_off or lower g_on (the ties' and the group's conductances), "
                "or tie the group to ground through a resistor; engine='pwl' or 'trbdf2' solve "
                "it to about eps * ratio of the tie voltages");
        }
    }

    void refuse_stateless_null_(const topology::SwitchStateMask& mask, const DenseMatrix& Gaa,
                                const DenseMatrix& Gas, const DenseMatrix& Gsa,
                                const std::vector<Index>& arows, const Vector& u) const {
        const Index na = Gaa.rows(), ns = Gas.cols();
        // the null vector of X's rows (left) or columns, descaled; empty at full rank
        auto null_of = [](const DenseMatrix& X, bool left) -> Vector {
            Vector dr(X.rows()), dc(X.cols());
            for (Index i = 0; i < X.rows(); ++i) {
                const Real m = X.row(i).cwiseAbs().maxCoeff();
                dr[i] = m > Real{0} ? Real{1} / m : Real{1};
            }
            const DenseMatrix Xr = dr.asDiagonal() * X;
            for (Index j = 0; j < X.cols(); ++j) {
                const Real m = Xr.col(j).cwiseAbs().maxCoeff();
                dc[j] = m > Real{0} ? Real{1} / m : Real{1};
            }
            const Eigen::JacobiSVD<DenseMatrix> svd(Xr * dc.asDiagonal(),
                                                    left ? Eigen::ComputeFullU : Eigen::ComputeFullV);
            const Vector& sg = svd.singularValues();
            const Index n = left ? X.rows() : X.cols();
            const Real tol = sg[0] * Real(std::max<Index>(n, 16))
                             * std::numeric_limits<Real>::epsilon() * Real{4};
            Index rho = 0;
            while (rho < sg.size() && sg[rho] > tol) ++rho;
            if (rho == n) return Vector{};
            return left ? Vector(dr.asDiagonal() * svd.matrixU().col(n - 1))
                        : Vector(dc.asDiagonal() * svd.matrixV().col(n - 1));
        };
        DenseMatrix X(na, na + ns), Y(na + ns, na);
        X << Gaa, Gas;
        Y << Gaa, Gsa;
        Vector dir = null_of(X, true);
        const bool left = dir.size() > 0;
        if (!left) dir = null_of(Y, false);
        if (dir.size() == 0) return;
        dir /= dir.cwiseAbs().maxCoeff();
        std::string who, lead;   // lead: the equation of weight 1, the residual's scale
        Real k = Real{0}, kscale = Real{0};
        for (Index i = 0; i < na; ++i) {
            const Real ui = u[arows[static_cast<Size>(i)]];
            k += dir[i] * ui;
            kscale += std::abs(dir[i] * ui);
            // a controlled source's gain spreads the weights: names down to 1e-10 of the lead
            if (std::abs(dir[i]) <= Real{1e-10}) continue;
            const auto info = describe_row(graph_, pool_, arows[static_cast<Size>(i)]);
            const std::string nm =
                info.kind == RowKind::SourceCurrent || info.kind == RowKind::InductorCurrent
                    ? std::string(graph_.branch_name(info.index)) : info.label;
            who += (who.empty() ? "" : ", ") + nm;
            if (lead.empty() && std::abs(dir[i]) == Real{1}) lead = nm;
        }
        const std::string head = "compute_lti_state_space: algebraic block G_aa is singular in "
            "a direction no capacitor or inductor enters (switch mask " + mask.to_string() + "): ";
        if (left && std::abs(k) > Real{1e-9} * kscale)
            throw std::runtime_error(head + std::format(
                "the circuit has no solution. The equations of {} (a loop of voltage sources "
                "or controlled-source outputs, or a cut-set of current sources) contradict each "
                "other by {:.6g} on the scale of {}'s equation (V for a source, A for a node). "
                "Check the source values and a controlled source's port order (in_pos, in_neg, "
                "out_pos, out_neg)", who, std::abs(k), lead));
        throw std::runtime_error(head + std::format(
            "the circuit has no unique solution. {} {} (voltage sources or controlled-source "
            "outputs in parallel or in a loop, or a node reached only through current "
            "sources). Check the circuit and a controlled source's port order (in_pos, "
            "in_neg, out_pos, out_neg)",
            left ? "The equations of " + who : "The currents / voltages of " + who,
            left ? "repeat each other" : "are fixed by no equation"));
    }

    [[nodiscard]] ContinuousLTI
    compute_lti_state_space(
        const topology::SwitchStateMask& mask,
        Real h_a = Real{1e-6},
        Real h_b = Real{5e-7}) const {
        // add-branch-form-ideal-switch task 8: the implicit engines'
        // per-mode structural pass before the extraction, refusing by the
        // same names (floating_node, ideal_voltage_loop, dependent_states);
        // this extractor is the exact engine's
        if (pool_.num_branch_switches() > 0) {
            BranchStructureChecker structure{graph_, pool_, "dsed", gauge_islands_};
            if (structure.active()) {
                const auto& ms = structure.check(mask, true);
                // an ON ideal diode closing a loop of sources and closed ideal
                // elements: the implicit engines turn it OFF and re-decide; the
                // exact engine poses the mode it is given, so it refuses it by name
                if (!ms.loop_diodes.empty()) {
                    const std::string d{graph_.branch_name(ms.loop_diodes.front())};
                    throw UnsupportedError(
                        "dsed", "ideal_voltage_loop", d, "Diode",
                        "engine 'dsed': the ideal diode '" + d + "' (R_on = 0), ON, closes a "
                        "loop of voltage sources and closed ideal elements (loop: "
                        + ms.loop_texts.front() + "): its current is undefined.");
                }
            }
        }
        // ---------------------------------------------------------
        // Steps 1-2 (v2.0 Phase 1): EXACT (G, C, b) split from the
        // assembler — no more two-assembly finite-difference
        // recovery (the old path subtracted J(h_a) − J(h_b), losing
        // precision to cancellation whenever the static conductance
        // was small against the companion terms; audit finding A.5).
        // With J(h) = G + (1/h)·C = G_static + (2/h)·M_dyn, the
        // recovery is algebraic: G_st = G, M_dyn = C / 2.
        // `h_a` / `h_b` are retained in the signature for API
        // compatibility but no longer participate.
        // ---------------------------------------------------------
        (void)h_a;
        (void)h_b;
        sparse::Matrix G_split, C_split;
        Vector b_a;
        assemble_segment_split(graph_, pool_, mask,
                                G_split, C_split, b_a);
        if (gauge_islands_) gauge_pin_(mask, G_split);

        const int n_mna = static_cast<int>(G_split.rows());
        const Vector b_orig = b_a;    // the general reduction's input

        // v2.0 Phase 3 item 4 (audit E.4): the matrix STAYS SPARSE.
        // The old path densified the full MNA here and later fed a
        // dense FullPivLU — O(n³) with full pivoting's constant —
        // per visited mode. Measured on an RC ladder: 0.9 ms at 50
        // states, 267 ms at 400, a clean ×8 per doubling. Every
        // block below now partitions by triplet routing and factors
        // G_aa with the kernel's sparse LU.
        sparse::Matrix G_st_sp = G_split;
        sparse::compress_in_place(G_st_sp);
        // NOTE: the mass matrix would be M_dyn = C_split / 2 (from
        // J(h) = G + (2/h)·M_dyn). It is NOT materialised: Step 7
        // applies M_ss^{-1} analytically as per-row 1/C and -1/L
        // scaling, and the coupled case that would need the real
        // matrix is rejected before it (see the guard there). The
        // previous code built it and congruence-transformed it with
        // an O(n^3) dense triple product whose result nothing read
        // (adversarial-review finding MDYN-DEAD).

        // ---------------------------------------------------------
        // Step 3: walk pool to identify caps + inductors. Caps may
        //         be GROUNDED (one terminal == kGround) or FLOATING
        //         (both terminals non-ground). Floating caps are
        //         re-oriented in Step 3b and handled via a
        //         congruence transform in Step 3c (Phase 5.1b —
        //         see notes/DSED_BRIDGE_DESIGN.md §5.1b).
        // ---------------------------------------------------------
        struct CapInfo {
            Index from;       // raw branch.from (may be kGround)
            Index to;         // raw branch.to   (may be kGround)
            Real C;
            // Re-oriented in Step 3b: pos = state-bearing terminal,
            // neg = closer to anchor (may be the synthetic ground).
            // After Step 3b, pos is always a real MNA index.
            Index pos = kInvalidIndex;
            Index neg = kInvalidIndex;
        };
        struct IndInfo {
            Index branch_var;
            Real L;
            Index from;       // raw branch.from (for cycle detection)
            Index to;         // raw branch.to
        };
        std::vector<CapInfo> caps;
        std::vector<IndInfo> inds;
        for (Index bid = 0; bid < graph_.num_branches(); ++bid) {
            const auto& branch = graph_.branch(bid);
            if (branch.kind != topology::BranchKind::PassiveLinear) {
                continue;
            }
            const auto k = pool_.kind_of(branch.id);
            if (k == DevicePool::StoredKind::Capacitor) {
                if (branch.from == kGround && branch.to == kGround) {
                    throw std::runtime_error(
                        "compute_lti_state_space: capacitor has "
                        "both terminals on ground (short circuit).");
                }
                caps.push_back({
                    branch.from, branch.to,
                    pool_.capacitor_params(branch.id).C,
                });
            } else if (k == DevicePool::StoredKind::Inductor) {
                const Index bv = pool_.branch_var_id_for_inductor(
                    branch.id, graph_);
                inds.push_back({
                    bv,
                    pool_.inductor_params(branch.id).L,
                    branch.from,
                    branch.to,
                });
            }
        }

        // -----------------------------------------------------------------
        // Inductor cycle detection (Bridge.9). Inductors form a graph
        // over MNA nodes; a CYCLE in this graph creates a KVL constraint
        // on di_L/dt that makes the per-mode A matrix singular (the
        // Schur complement on G_aa fails because the inductor branch-
        // var rows of G_ss are linearly dependent). The dual problem
        // for caps (floating + parallel) has a coordinate-change fix
        // (Phase 5.1b); for inductors the same fix exists in theory
        // but is much rarer in real PE circuits — we reject the
        // pathological case with a clear error and a workaround
        // pointer (merge into a single equivalent inductor).
        //
        // Detection: union-find over MNA nodes + ground sentinel,
        // union by inductor edges, detect cycle when both endpoints
        // are already in the same component.
        // -----------------------------------------------------------------
        if (!inds.empty()) {
            const Index kGroundIdx_ind = static_cast<Index>(n_mna);
            const Index kNodeCount_ind = kGroundIdx_ind + 1;
            auto map_idx_ind = [&](Index n) {
                return n == kGround ? kGroundIdx_ind : n;
            };
            std::vector<Index> uf_ind(kNodeCount_ind);
            std::iota(uf_ind.begin(), uf_ind.end(), Index{0});
            auto find_root_ind = [&](Index x) {
                while (uf_ind[x] != x) {
                    uf_ind[x] = uf_ind[uf_ind[x]];
                    x = uf_ind[x];
                }
                return x;
            };
            for (const auto& l : inds) {
                Index a = find_root_ind(map_idx_ind(l.from));
                Index b = find_root_ind(map_idx_ind(l.to));
                if (a == b) {
                    throw std::runtime_error(std::format(
                        "compute_lti_state_space: inductors form a "
                        "cycle closed by {} (parallel "
                        "inductors or longer all-"
                        "inductor loops). The KVL around the loop "
                        "creates a linear dependency on di_L/dt that "
                        "makes the LTI state-space singular. Merge "
                        "the looping inductors into a single equivalent "
                        "inductor upstream (parallel inductors: "
                        "L_eq = (L1·L2)/(L1+L2); series in the same "
                        "loop with mutual coupling: use Pulsim's "
                        "transformer/coupled-inductor API).",
                        row_label(graph_, pool_, l.branch_var)));
                }
                uf_ind[a] = b;
            }
        }

        // -----------------------------------------------------------------
        // The general (dense) reduction, taken only where the structural
        // path above cannot reduce the mode: a capacitor loop (a capacitor
        // closing a loop of capacitors or of capacitors and voltage
        // sources), an inductor loop or cut-set (G_aa singular: a node or an
        // island reached only through inductors / current sources),
        // magnetically coupled inductors (a non-diagonal mass), or a circuit
        // without reactive state. Every mode the structural path reduces is
        // left to it (bit-identical). add-exact-propagator-strategy
        // DECISIONS, reduced state per mode.
        //
        // States are those the structural path would choose: the
        // capacitors of a spanning forest of the capacitor graph (same BFS,
        // same orientation; a capacitor closing a loop is a link, not a
        // state) by capacitor index, then every inductor. With
        //   M̃ ẏ + G̃ y + ũ = 0,  M̃ = Tᵀ(C/2)T,  G̃ = TᵀGT,  ũ = Tᵀb,
        // M̃ lives on the state rows only (M_ss: C of the tree plus the
        // links, −L with the mutual terms). Index 1 (G_aa regular) is the
        // Schur complement with the full M_ss. Index 2 (G_aa singular,
        // left / right null spaces W / N of dimension d): the algebraic rows
        // W impose K x = k on the states (K = Wᵀ G_as), and the null part of
        // the algebraic unknowns, a = −G_aa⁺(G_as x + u_a) + N μ, is fixed
        // by the hidden constraint K ẋ = 0. The flow ẋ = Π f keeps every
        // consistent state consistent; K, k and the energy weight ride on
        // the result for the projection at mode entry.
        // -----------------------------------------------------------------
        auto general = [&]() -> ContinuousLTI {
            const int n = n_mna;
            const int nc = static_cast<int>(caps.size());
            const Index gnd = static_cast<Index>(n);
            auto mi = [&](Index x) { return x == kGround ? gnd : x; };
            std::vector<std::vector<std::pair<Index, int>>> adj(static_cast<Size>(n) + 1);
            for (int k = 0; k < nc; ++k) {
                adj[static_cast<Size>(mi(caps[k].from))].push_back({mi(caps[k].to), k});
                adj[static_cast<Size>(mi(caps[k].to))].push_back({mi(caps[k].from), k});
            }
            std::vector<char> vis(static_cast<Size>(n) + 1, char{0});
            std::vector<std::array<Index, 2>> tree;   // (pos, neg), BFS order
            std::vector<Index> cap_pos(static_cast<Size>(nc), kInvalidIndex);
            auto bfs = [&](Index root) {
                std::queue<Index> q;
                q.push(root);
                vis[static_cast<Size>(root)] = 1;
                while (!q.empty()) {
                    const Index u = q.front();
                    q.pop();
                    for (auto [v, k] : adj[static_cast<Size>(u)]) {
                        if (vis[static_cast<Size>(v)]) continue;
                        vis[static_cast<Size>(v)] = 1;
                        tree.push_back({v, u});
                        cap_pos[static_cast<Size>(k)] = v;
                        q.push(v);
                    }
                }
            };
            bfs(gnd);
            for (Index i = 0; i < static_cast<Index>(n); ++i) {
                if (!vis[static_cast<Size>(i)] && !adj[static_cast<Size>(i)].empty()) bfs(i);
            }
            DenseMatrix Tg = DenseMatrix::Identity(n, n);
            for (auto it = tree.rbegin(); it != tree.rend(); ++it) {
                if ((*it)[1] == gnd) continue;
                Tg.col((*it)[1]) += Tg.col((*it)[0]);
            }
            std::vector<Index> srows;
            std::vector<bool> scap;
            std::vector<Real> smass;
            for (int k = 0; k < nc; ++k) {
                if (cap_pos[static_cast<Size>(k)] == kInvalidIndex) continue;   // a link
                srows.push_back(cap_pos[static_cast<Size>(k)]);
                scap.push_back(true);
            }
            for (const auto& l : inds) {
                srows.push_back(l.branch_var);
                scap.push_back(false);
            }
            const int ns = static_cast<int>(srows.size());
            std::vector<int> spos(static_cast<Size>(n), -1);
            for (int i = 0; i < ns; ++i) spos[static_cast<Size>(srows[static_cast<Size>(i)])] = i;
            std::vector<Index> arows;
            for (int r = 0; r < n; ++r) {
                if (spos[static_cast<Size>(r)] < 0) arows.push_back(r);
            }
            const int na = static_cast<int>(arows.size());
            const DenseMatrix Gt = Tg.transpose() * DenseMatrix(G_split) * Tg;
            const DenseMatrix Mt = Tg.transpose() * (DenseMatrix(C_split) * Real{0.5}) * Tg;
            auto sub = [](const DenseMatrix& X, const std::vector<Index>& r,
                          const std::vector<Index>& c) {
                DenseMatrix Y(static_cast<Index>(r.size()), static_cast<Index>(c.size()));
                for (Size i = 0; i < r.size(); ++i)
                    for (Size j = 0; j < c.size(); ++j) Y(static_cast<Index>(i), static_cast<Index>(j)) = X(r[i], c[j]);
                return Y;
            };
            const DenseMatrix Gss = sub(Gt, srows, srows), Gsa = sub(Gt, srows, arows);
            const DenseMatrix Gas = sub(Gt, arows, srows), Gaa = sub(Gt, arows, arows);
            const DenseMatrix Mss = sub(Mt, srows, srows);
            if (na > 0 && ns > 0) {      // (maxCoeff of an empty block is undefined)
                const Real mmax = Mt.cwiseAbs().maxCoeff();
                const Real off = std::max(sub(Mt, srows, arows).cwiseAbs().maxCoeff(),
                                          sub(Mt, arows, arows).cwiseAbs().maxCoeff());
                if (off > Real{1e-12} * mmax) {
                    throw std::runtime_error(
                        "compute_lti_state_space: a reactive element lies on a "
                        "coordinate the capacitor forest does not carry (general "
                        "reduction); use engine='pwl' or 'trbdf2'.");
                }
            }
            // energy weight: C on the capacitor block, L (sign flipped) on
            // the inductor block
            DenseMatrix E = Mss;
            for (int i = 0; i < ns; ++i) {
                if (!scap[static_cast<Size>(i)]) {
                    E.row(i) *= Real{-1};
                }
            }
            for (int i = 0; i < ns; ++i) smass.push_back(std::abs(Mss(i, i)));
            Eigen::FullPivLU<DenseMatrix> mlu(Mss);
            if (ns > 0) {
                // the energy weight must be positive definite, by the structural
                // path's criterion on the unit-diagonal scaling (a pivot of
                // sqrt(1 − k²) ≤ 1e-6 is |k| = 1 to rounding): refused by name
                const Vector dinv = E.diagonal().cwiseAbs().cwiseSqrt().cwiseInverse();
                const DenseMatrix En = dinv.asDiagonal() * E * dinv.asDiagonal();
                const Eigen::LLT<DenseMatrix> ellt(En);
                if (!dinv.allFinite() || ellt.info() != Eigen::Success
                    || ellt.matrixL().toDenseMatrix().diagonal().minCoeff() <= Real{1e-6}) {
                    throw_coupling_not_pd_();
                }
            }
            // G_aa: rank-revealing. The structural path found it singular
            // (its sparse LU failed, or the equilibrated block is past the
            // same cut as below).
            DenseMatrix P = DenseMatrix::Zero(na, na), W(na, 0), N(na, 0);
            if (na > 0) {
                // on the equilibrated block Gs = Dr·G_aa·Dc (rows, then columns,
                // to a unit largest entry), the scale the structural path's rank
                // check uses (cond₁ after its G_aa⁻¹): a cancellation pivot is
                // ~eps there whatever the conductance scale
                Vector dr(na), dc(na);
                for (int i = 0; i < na; ++i) {
                    const Real m = Gaa.row(i).cwiseAbs().maxCoeff();
                    dr[i] = m > Real{0} ? Real{1} / m : Real{1};
                }
                const DenseMatrix Gr = dr.asDiagonal() * Gaa;
                for (int j = 0; j < na; ++j) {
                    const Real m = Gr.col(j).cwiseAbs().maxCoeff();
                    dc[j] = m > Real{0} ? Real{1} / m : Real{1};
                }
                const DenseMatrix Gs = Gr * dc.asDiagonal();
                Eigen::JacobiSVD<DenseMatrix> svd(Gs, Eigen::ComputeFullU | Eigen::ComputeFullV);
                const Vector& sg = svd.singularValues();
                const Real tol = sg.size() ? sg[0] * Real(std::max(na, 16))
                                             * std::numeric_limits<Real>::epsilon() * Real{4}
                                           : Real{0};
                int rho = 0;
                while (rho < na && sg[rho] > tol) ++rho;
                const int d = na - rho;
                // G_aa = Dr⁻¹·Gs·Dc⁻¹: generalized inverse Dc·Gs⁺·Dr, left null
                // space Dr·U₀, right null space Dc·V₀
                P = dc.asDiagonal()
                    * (svd.matrixV().leftCols(rho)
                       * sg.head(rho).cwiseInverse().asDiagonal()
                       * svd.matrixU().leftCols(rho).transpose())
                    * dr.asDiagonal();
                W = dr.asDiagonal() * svd.matrixU().rightCols(d);
                N = dc.asDiagonal() * svd.matrixV().rightCols(d);
            }
            const int d = static_cast<int>(W.cols());
            if (d > 0) refuse_weak_group_(mask, Gaa, N, arows);
            // f(x, u) = Af·x + Fs·u_s + Fa·u_a
            DenseMatrix Af(ns, ns), Fs(ns, ns), Fa(ns, na);
            DenseMatrix PGas = P * Gas;
            DenseMatrix PGas_lo, P_lo;   // filled where the refinement replaced the operators
            if (ns > 0) {
                DenseMatrix S = Gsa * PGas - Gss, GsaP = Gsa * P;
                // The solves refined as above, for a rank-deficient G_aa too (d > 0: an
                // inductor cut-set, a floating group). P is an explicit (pseudo-)inverse:
                // P·G_as cancels the group's common mode (1/g_tie) down to its differential
                // part, so it carries g_in·eps·g_in/g_tie of rounding into S. Unrefined at
                // d > 0, a 1e6 S ON diode in a group tied by 1 MΩ put ±100 S on the row of
                // a 100 µF ‖ 5 Ω capacitor (−0.2 S): the mode had an eigenvalue of
                // +1.16e6 /s and an ideal LLC (L_r in series with the primary) read 6277 V
                // for 28.5 V. The iteration x += P·(r − G_aa·x) has P·r as its fixed point
                // (r − G_aa·P·r lies in P's kernel); in floating point that residual part is
                // of the size of r and adds eps·|P|·|r| per pass, so a column whose
                // corrections stop shrinking keeps its plain value, as before.
                if (na > 0) {
                    Vector xb = Vector::Zero(na), Sb = Vector::Zero(ns);
                    refine_schur_(Gaa.sparseView(), Gas.sparseView(), Gsa.sparseView(),
                                  Gss.sparseView(), Vector::Zero(na), Vector::Zero(ns),
                                  [&](const Vector& r, Vector& o) { o = P * r; },
                                  PGas, xb, P, S, Sb, GsaP, &PGas_lo, nullptr, &P_lo);
                }
                Af = mlu.solve(S);
                Fs = -mlu.inverse();
                Fa = mlu.solve(GsaP);
            }
            DenseMatrix Rax = -PGas, Ras = DenseMatrix::Zero(na, ns), Raa = -P;
            const bool with_lo = PGas_lo.size() > 0 && P_lo.size() > 0;
            DenseMatrix Rax_lo, Raa_lo;
            if (with_lo) {
                Rax_lo = -PGas_lo;
                Raa_lo = -P_lo;
            }
            // a + b − s, for s = the rounded sum the code below forms (TwoSum's error term)
            const auto sum_err = [](const DenseMatrix& a, const DenseMatrix& b,
                                    const DenseMatrix& s) -> DenseMatrix {
                const DenseMatrix bp = s - a;
                return (a - (s - bp)) + (b - bp);
            };
            DenseMatrix K(d, ns);
            Vector kc = Vector::Zero(d);
            const Vector u_const = Tg.transpose() * b_orig;
            Vector ua_const(na);
            for (int i = 0; i < na; ++i) ua_const[i] = u_const[arows[static_cast<Size>(i)]];
            if (d > 0) {
                if (ns == 0) {
                    throw std::runtime_error(
                        "compute_lti_state_space: algebraic block G_aa is singular "
                        "and the circuit has no state to carry the constraint.");
                }
                K = W.transpose() * Gas;
                const DenseMatrix MinvGsaN = mlu.solve(Gsa * N);
                const DenseMatrix H = K * MinvGsaN;
                Eigen::FullPivLU<DenseMatrix> hlu(H);
                // isInvertible() is relative to H's own largest pivot, so an H that is
                // rounding of K·M⁻¹G_sa·N (no state fixes the null direction: a floating
                // group whose ties fell under the SVD cut) passed and its 1/rounding
                // inverse sent the group to 1e17 V. The same cut as the SVD's, on the
                // scale H has without cancellation.
                const DenseMatrix Minv = mlu.inverse();
                const Real h_scale = ((W.cwiseAbs().transpose() * Gas.cwiseAbs())
                                      * Minv.cwiseAbs() * (Gsa.cwiseAbs() * N.cwiseAbs()))
                                         .maxCoeff();
                if (hlu.isInvertible()
                    && !(hlu.matrixLU().diagonal().cwiseAbs().minCoeff()
                         > Real{4} * Real(std::max(d, 16))
                               * std::numeric_limits<Real>::epsilon() * h_scale)) {
                    // name the group by its node with the largest null-vector entry
                    std::string where;
                    Real nmax = Real{0};
                    for (int i = 0; i < na; ++i) {
                        const Real ni = N.row(i).cwiseAbs().maxCoeff();
                        const auto info = describe_row(graph_, pool_,
                                                       static_cast<Index>(arows[static_cast<Size>(i)]));
                        if (info.kind == RowKind::NodeVoltage && ni > nmax) {
                            nmax = ni;
                            where = info.label;
                        }
                    }
                    throw SingularError(
                        "compute_lti_state_space: algebraic block G_aa is numerically "
                        "singular at " + (where.empty() ? std::string{"a node group"} : where)
                        + ": a direction it cannot resolve (a node group tied to "
                        "the rest only by conductances below its rounding) is fixed by "
                        "no state for this switch mask.");
                }
                if (!hlu.isInvertible()) {
                    throw std::runtime_error(
                        "compute_lti_state_space: algebraic block G_aa is singular "
                        "beyond a capacitor loop / inductor cut-set (index > 2): "
                        "circuit topology does not have a unique algebraic solution "
                        "for this switch mask.");
                }
                refuse_stateless_null_(mask, Gaa, Gas, Gsa, arows, Tg.transpose() * b_orig);
                const DenseMatrix G = hlu.solve(K);            // H⁻¹K (d × ns)
                DenseMatrix Pi = DenseMatrix::Identity(ns, ns) - MinvGsaN * G;
                // K·Π = 0 is what keeps a consistent state on K·x = k; formed as I − a·(K/(K·a))
                // it holds only to rounding (a shorted 10 nF read Π = 5.6e-17 on 3 of 17 one-ulp
                // values of C, and the sine's coupling column leaked 1.1e-8 V/s per A into the
                // cap: 1e-13 V by the first turn-off, which hid the turn-on). One refinement
                // step takes K·Π from O(u) to O(u²).
                Pi -= MinvGsaN * hlu.solve(K * Pi);
                // a gains N·μ, μ = H⁻¹K·f
                const DenseMatrix Rax0 = with_lo ? Rax : DenseMatrix(), Raa0 = with_lo ? Raa : DenseMatrix();
                Rax += N * (G * Af);
                Ras = N * (G * Fs);
                Raa += N * (G * Fa);
                if (with_lo) {
                    Rax_lo += sum_err(Rax0, N * (G * Af), Rax);
                    Raa_lo += sum_err(Raa0, N * (G * Fa), Raa);
                }
                Af = Pi * Af;
                Fs = Pi * Fs;
                Fa = Pi * Fa;
                kc = -(W.transpose() * ua_const);
                // a time-varying source on a constraint would drive the
                // dependent state by its derivative: not modelled -> refuse
                const DenseMatrix WTa = W.transpose() * sub(Tg.transpose(), arows, [&] {
                    std::vector<Index> all(static_cast<Size>(n));
                    std::iota(all.begin(), all.end(), Index{0});
                    return all;
                }());
                using SK = DevicePool::StoredKind;
                for (Index bid = 0; bid < graph_.num_branches(); ++bid) {
                    if (!pool_.is_registered(bid)) continue;
                    const auto k = pool_.kind_of(bid);
                    Vector st = Vector::Zero(n);
                    if (k == SK::PWMVoltageSource || k == SK::SineVoltageSource
                        || k == SK::PulseVoltageSource) {
                        st[pool_.branch_var_id_for_source(bid, graph_)] = Real{1};
                    } else if (k == SK::SineCurrentSource || k == SK::PulseCurrentSource
                               || k == SK::PwlCurrentSource) {
                        const auto& br = graph_.branch(bid);
                        if (br.from >= 0) st[br.from] = Real{1};
                        if (br.to >= 0) st[br.to] = Real{-1};
                    } else {
                        continue;
                    }
                    if ((WTa * st).cwiseAbs().maxCoeff()
                        > Real{1e-9} * std::max(Real{1}, WTa.cwiseAbs().maxCoeff())) {
                        // refused by name (dsed-only extractor): the capacitor-source
                        // loop of an ON ideal diode (v_C = v_s(t) - V_f) is not posed
                        throw UnsupportedError("dsed", "source_capacitor_loop",
                            std::string{graph_.branch_name(bid)}, "Source", std::format(
                            "compute_lti_state_space: the time-varying source {} sits "
                            "in a capacitor loop / inductor cut-set: the dependent "
                            "state follows the source's derivative, which the exact "
                            "kernel does not model. Use engine='pwl' or 'trbdf2'.",
                            row_label(graph_, pool_, pool_.is_registered(bid) && graph_.branch(bid).kind == topology::BranchKind::Source
                                      && (k == SK::PWMVoltageSource || k == SK::SineVoltageSource || k == SK::PulseVoltageSource)
                                      ? pool_.branch_var_id_for_source(bid, graph_) : Index{0})));
                    }
                }
            }
            // u = Tᵀ b: F_u (ns × n) and R_u (na × n) act on the whole u
            DenseMatrix Fu = DenseMatrix::Zero(ns, n), Ru = DenseMatrix::Zero(na, n);
            for (int i = 0; i < ns; ++i) {
                Fu.col(srows[static_cast<Size>(i)]) = Fs.col(i);
                Ru.col(srows[static_cast<Size>(i)]) = Ras.col(i);
            }
            for (int i = 0; i < na; ++i) {
                Fu.col(arows[static_cast<Size>(i)]) = Fa.col(i);
                Ru.col(arows[static_cast<Size>(i)]) = Raa.col(i);
            }
            DenseMatrix Bp = Fu * Tg.transpose();                 // ns × n
            Vector b_red = Bp * b_orig;
            DenseMatrix Y = DenseMatrix::Zero(n, ns);             // y_T from x
            DenseMatrix Yb = DenseMatrix::Zero(n, n);             // y_T from u
            for (int i = 0; i < ns; ++i) Y(srows[static_cast<Size>(i)], i) = Real{1};
            for (int i = 0; i < na; ++i) {
                Y.row(arows[static_cast<Size>(i)]) = Rax.row(i);
                Yb.row(arows[static_cast<Size>(i)]) = Ru.row(i);
            }
            DenseMatrix rs = Tg * Y;
            DenseMatrix rb = Tg * Yb * Tg.transpose();
            Vector rc = rb * b_orig;
            DenseMatrix rs_lo, rb_lo;
            Vector rc_lo;
            if (with_lo) {
                DenseMatrix Y_lo = DenseMatrix::Zero(n, ns), Yb_lo = DenseMatrix::Zero(n, n);
                for (int i = 0; i < na; ++i) {
                    Y_lo.row(arows[static_cast<Size>(i)]) = Rax_lo.row(i);
                    for (int j = 0; j < na; ++j)
                        Yb_lo(arows[static_cast<Size>(i)], arows[static_cast<Size>(j)]) = Raa_lo(i, j);
                }
                const DenseMatrix TgD = Tg, TgT = Tg.transpose();
                rs_lo = product_lo_(TgD, nullptr, Y, &Y_lo, rs);
                const DenseMatrix Z = TgD * Yb;
                const DenseMatrix Z_lo = product_lo_(TgD, nullptr, Yb, &Yb_lo, Z);
                rb_lo = product_lo_(Z, &Z_lo, TgT, nullptr, rb);
                const DenseMatrix bm = b_orig;
                rc_lo = product_lo_(rb, &rb_lo, bm, nullptr, DenseMatrix(rc)).col(0);
            }
            ContinuousLTI out{std::move(Af), std::move(b_red), std::move(srows), std::move(scap),
                              std::move(Bp), std::move(rs), std::move(rc), std::move(rb),
                              std::move(smass), {}, {}, {}, {}, {}};
            out.constraint_K = std::move(K);
            out.constraint_k = std::move(kc);
            out.energy_weight = std::move(E);
            out.recover_from_state_lo = std::move(rs_lo);
            out.recover_const_lo = std::move(rc_lo);
            out.recover_from_b_lo = std::move(rb_lo);
            for (const Index r : out.state_row_indices)
                out.state_labels.push_back(record_label_(r));
            // devices as pwl names them: the branch rows (switches, sources,
            // inductors) that carry the constraint; node rows only if none does
            std::vector<Index> crow;
            for (int i = 0; i < W.rows(); ++i)
                if (d > 0 && W.row(i).cwiseAbs().maxCoeff() > Real{1e-9})
                    crow.push_back(arows[static_cast<Size>(i)]);
            // (a branch-form switch first: impulse_losses books the record to
            // devices[0], and a source in the same loop is not the cause)
            auto is_switch_row = [&](Index r) {
                for (Index b = 0; b < graph_.num_branches(); ++b)
                    if (pool_.is_registered(b) && pool_.is_branch_form(b)
                        && pool_.branch_var_id_for_switch(b, graph_) == r) return true;
                return false;
            };
            const bool any_branch = std::any_of(crow.begin(), crow.end(),
                [&](Index r) { return r >= graph_.num_nodes(); });
            std::stable_partition(crow.begin(), crow.end(), is_switch_row);
            for (const Index r : crow)
                if (!any_branch || r >= graph_.num_nodes())
                    out.constraint_devices.push_back(record_label_(r));
            return out;
        };

        const int n_cap = static_cast<int>(caps.size());
        const int n_ind = static_cast<int>(inds.size());
        const int n_state = n_cap + n_ind;
        if (n_state == 0) {
            // A static mode (no capacitor, no inductor): nothing to
            // propagate, every unknown is algebraic, x = −G⁻¹(b + b_extra).
            // The exact engine still lands its events (source corners,
            // switch edges, diode predicates read through this map);
            // add-exact-propagator-strategy DECISIONS, static circuits.
            auto solver = sparse::make_default_solver();
            if (!solver->analyze(G_st_sp) || !solver->factorize(G_st_sp)) {
                throw std::runtime_error(
                    "compute_lti_state_space: algebraic block "
                    "G_aa is singular in a static mode; circuit "
                    "topology does not have a unique algebraic "
                    "solution for this switch mask.");
            }
            DenseMatrix Ginv(n_mna, n_mna);
            Vector rhs = Vector::Zero(n_mna), sol;
            for (int j = 0; j < n_mna; ++j) {
                rhs[j] = Real{1};
                solver->solve(rhs, sol);
                Ginv.col(j) = sol;
                rhs[j] = Real{0};
            }
            Vector rec_const0 = -(Ginv * b_a);
            return ContinuousLTI{DenseMatrix(0, 0), Vector(0), {}, {},
                                 DenseMatrix(0, n_mna), DenseMatrix(n_mna, 0),
                                 std::move(rec_const0), DenseMatrix(-Ginv), {},
                                 {}, {}, {}, {}, {}};
        }

        // Declared OUTSIDE the n_cap > 0 block so it stays in scope
        // for the B-projection construction in Step 7. Defaults to
        // identity (no congruence) for grounded-only or no-cap cases.
        DenseMatrix T = DenseMatrix::Identity(n_mna, n_mna);
        bool t_is_identity = true;

        // ---------------------------------------------------------
        // Step 3b: orient each cap via BFS over the cap-edge graph.
        //
        // We model caps as undirected edges between MNA nodes (with
        // a synthetic node `n_mna` representing the ground rail).
        // For each connected component of cap edges we pick an
        // *anchor*:
        //   - If the component touches ground, anchor = synthetic
        //     ground (every node in the component carries a cap
        //     state).
        //   - Otherwise, anchor = lowest-index MNA node in the
        //     component (the anchor stays algebraic; all other
        //     nodes carry a cap state).
        //
        // BFS from the anchor orients each tree edge as
        //   pos = farther-from-anchor, neg = closer-to-anchor.
        // A cap that doesn't end up as a tree edge means parallel
        // caps formed a cycle — that's deferred (merge upstream).
        // ---------------------------------------------------------
        if (n_cap > 0) {
            const Index kGroundIdx = static_cast<Index>(n_mna);
            const Index kNodeCount = kGroundIdx + 1;

            auto map_idx = [&](Index n) {
                return n == kGround ? kGroundIdx : n;
            };

            // Union-find over [0, n_mna] to identify components
            std::vector<Index> uf(kNodeCount);
            std::iota(uf.begin(), uf.end(), Index{0});
            auto find_root = [&](Index x) {
                while (uf[x] != x) { uf[x] = uf[uf[x]]; x = uf[x]; }
                return x;
            };
            auto unite = [&](Index a, Index b) {
                a = find_root(a);
                b = find_root(b);
                if (a != b) uf[a] = b;
            };
            for (const auto& c : caps) {
                unite(map_idx(c.from), map_idx(c.to));
            }

            // Anchor per component: prefer ground; otherwise lowest
            // MNA index that's present in the component.
            std::vector<Index> root_to_anchor(kNodeCount, kInvalidIndex);
            // First pass: stamp ground anchors.
            {
                Index r = find_root(kGroundIdx);
                root_to_anchor[r] = kGroundIdx;
            }
            // Second pass: stamp lowest-MNA-index for non-grounded
            // components (skip if already ground-anchored).
            for (Index i = 0; i < static_cast<Index>(n_mna); ++i) {
                Index r = find_root(i);
                if (root_to_anchor[r] == kGroundIdx) continue;
                if (root_to_anchor[r] == kInvalidIndex
                    || i < root_to_anchor[r]) {
                    root_to_anchor[r] = i;
                }
            }

            // Cap-edge adjacency over MNA + ground sentinel
            std::vector<std::vector<std::pair<Index, int>>> adj(kNodeCount);
            for (int k = 0; k < n_cap; ++k) {
                const Index a = map_idx(caps[k].from);
                const Index b = map_idx(caps[k].to);
                adj[a].push_back({b, k});
                adj[b].push_back({a, k});
            }

            // BFS from each anchor, recording tree edges (cap indices)
            // in BFS-discovery order.
            std::vector<int> bfs_cap_order;
            bfs_cap_order.reserve(n_cap);
            std::vector<char> visited(kNodeCount, char{0});
            for (Index r = 0; r < kNodeCount; ++r) {
                if (find_root(r) != r) continue;          // not a root
                Index anchor = root_to_anchor[r];
                if (anchor == kInvalidIndex) continue;    // empty comp
                if (visited[anchor]) continue;            // already done
                std::queue<Index> q;
                q.push(anchor);
                visited[anchor] = char{1};
                while (!q.empty()) {
                    Index u = q.front(); q.pop();
                    for (auto [v, cap_k] : adj[u]) {
                        if (visited[v]) continue;
                        visited[v] = char{1};
                        // Orient: pos = farther-from-anchor (v),
                        //         neg = closer-to-anchor   (u)
                        caps[cap_k].pos = v;
                        caps[cap_k].neg = u;
                        bfs_cap_order.push_back(cap_k);
                        q.push(v);
                    }
                }
            }

            // Any cap left unoriented = parallel-cap cycle. Defer.
            for (int k = 0; k < n_cap; ++k) {
                if (caps[k].pos == kInvalidIndex) {
                    // a capacitor loop: one cap is a link, not a state
                    return general();
                }
                // The anchor (kGroundIdx OR a real MNA node) can be
                // a `neg` value. The `pos` is always a real MNA row.
                if (caps[k].pos == kGroundIdx) {
                    // Shouldn't happen: BFS from anchor visits non-
                    // anchor nodes as `v`; `v == kGroundIdx` is only
                    // possible if a non-ground anchor had a cap to
                    // ground, but then ground would have been in the
                    // component and already anchored. Defensive guard.
                    throw std::logic_error(
                        "compute_lti_state_space: internal BFS "
                        "produced kGroundIdx as a cap `pos`.");
                }
            }

            // -----------------------------------------------------
            // Step 3c: build T (sparse), apply congruence transform.
            //
            //   G_new = T^T · G_st · T
            //   b_new = T^T · b_a
            // (The mass matrix would transform the same way; it is
            // never materialised — see the note at Step 2.)
            //
            // T is constructed by processing tree edges in *reverse*
            // BFS order and doing T.col(neg) += T.col(pos). After
            // this, T col `anchor` carries 1's at every node in the
            // grounded component (subtree under anchor), so the
            // anchor's row of M_new is zero — algebraic.
            // -----------------------------------------------------
            // Build T in place (start identity, was declared above
            // for outer-scope access).
            for (auto it = bfs_cap_order.rbegin();
                 it != bfs_cap_order.rend(); ++it) {
                const auto& c = caps[*it];
                // If `neg` is the synthetic ground (grounded cap on
                // a leaf of the tree), there's no column to update.
                if (c.neg == kGroundIdx) continue;
                T.col(c.neg) += T.col(c.pos);
            }

            // Skip the congruence apply if T is exactly identity
            // (no floating caps → grounded-only circuit → T = I).
            // This is the buck-CCM regression fast path.
            t_is_identity = T.isIdentity();
            if (!t_is_identity) {
                // Congruence applied SPARSELY: T is near-identity
                // (one extra entry per floating cap), so Tᵀ·G·T
                // keeps the sparsity the dense product destroyed.
                const sparse::Matrix Ts = T.sparseView();
                sparse::Matrix G_tmp =
                    (Ts.transpose() * G_st_sp * Ts).pruned();
                sparse::compress_in_place(G_tmp);
                G_st_sp = std::move(G_tmp);
                b_a = T.transpose() * b_a;
            }
        }

        // ---------------------------------------------------------
        // Step 4: build the state-row index list (caps first, then
        // inductors) and the algebraic-row index list.
        //
        // For each cap, the state row is the `pos` MNA index (where
        // T put the +C diagonal of M_new). For each inductor, the
        // state row is its branch_var (T leaves inductor rows alone).
        // ---------------------------------------------------------
        std::vector<Index> state_rows;
        std::vector<bool> state_is_cap;
        state_rows.reserve(n_state);
        state_is_cap.reserve(n_state);
        for (const auto& c : caps) {
            state_rows.push_back(c.pos);
            state_is_cap.push_back(true);
        }
        for (const auto& i : inds) {
            state_rows.push_back(i.branch_var);
            state_is_cap.push_back(false);
        }

        std::vector<bool> is_state(n_mna, false);
        for (Index r : state_rows) is_state[r] = true;
        std::vector<Index> alg_rows;
        for (int r = 0; r < n_mna; ++r) {
            if (!is_state[r]) alg_rows.push_back(r);
        }
        const int n_alg = static_cast<int>(alg_rows.size());

        // ---------------------------------------------------------
        // Step 5: partition into [SS, SA, AS, AA] by TRIPLET
        // ROUTING — one pass over the nonzeros, no dense scans.
        // ---------------------------------------------------------
        std::vector<int> state_pos(n_mna, -1), alg_pos(n_mna, -1);
        for (int i = 0; i < n_state; ++i) {
            state_pos[state_rows[i]] = i;
        }
        for (int i = 0; i < n_alg; ++i) {
            alg_pos[alg_rows[i]] = i;
        }
        std::vector<sparse::Triplet> t_ss, t_sa, t_as, t_aa;
        for (int col = 0; col < G_st_sp.outerSize(); ++col) {
            for (sparse::Matrix::InnerIterator it(G_st_sp, col); it;
                 ++it) {
                const int r = static_cast<int>(it.row());
                const int c = static_cast<int>(it.col());
                const Real v = it.value();
                if (state_pos[r] >= 0 && state_pos[c] >= 0) {
                    t_ss.emplace_back(state_pos[r], state_pos[c], v);
                } else if (state_pos[r] >= 0) {
                    t_sa.emplace_back(state_pos[r], alg_pos[c], v);
                } else if (state_pos[c] >= 0) {
                    t_as.emplace_back(alg_pos[r], state_pos[c], v);
                } else {
                    t_aa.emplace_back(alg_pos[r], alg_pos[c], v);
                }
            }
        }
        auto build_sp = [](int rows, int cols,
                            std::vector<sparse::Triplet>& ts) {
            sparse::Matrix m(rows, cols);
            m.setFromTriplets(ts.begin(), ts.end());
            m.makeCompressed();
            return m;
        };
        sparse::Matrix Gss_sp = build_sp(n_state, n_state, t_ss);
        sparse::Matrix Gsa_sp = build_sp(n_state, n_alg, t_sa);
        sparse::Matrix Gas_sp = build_sp(n_alg, n_state, t_as);
        sparse::Matrix Gaa_sp = build_sp(n_alg, n_alg, t_aa);
        Vector b_s(n_state);
        Vector b_a_v(n_alg);
        for (int i = 0; i < n_state; ++i) {
            b_s(i) = b_a(state_rows[i]);
        }
        for (int i = 0; i < n_alg; ++i) {
            b_a_v(i) = b_a(alg_rows[i]);
        }

        // ---------------------------------------------------------
        // Step 6: Schur-complement out the algebraic vars — same
        // algebra as ever:
        //   G_aa · x_a = -G_as · x_s - b_a_v
        //   Schur_G = G_sa · G_aa⁻¹ · G_as - G_ss
        //   B       = G_sa · G_aa⁻¹ · S_alg - S_state
        // but G_aa is factored ONCE by the kernel's sparse LU
        // (Gilbert-Peierls + COLAMD, v2.0 Phase 1a) and every
        // product keeps its sparse factor on the left. The scatter
        // matrices E_s/E_a and selectors S_state/S_alg are gone —
        // one 1 per row/column is an index write, not a matrix.
        // ---------------------------------------------------------
        DenseMatrix Schur_G(n_state, n_state);
        Vector Schur_b(n_state);
        DenseMatrix B = DenseMatrix::Zero(n_state, n_mna);
        DenseMatrix rec_state =
            DenseMatrix::Zero(n_mna, n_state);
        Vector rec_const = Vector::Zero(n_mna);
        DenseMatrix rec_b = DenseMatrix::Zero(n_mna, n_mna);
        for (int i = 0; i < n_state; ++i) {
            rec_state(state_rows[i], i) = Real{1};   // the scatter
        }
        // ContinuousLTI::recover_*_lo (a refined mode only)
        DenseMatrix rec_state_lo, rec_b_lo;
        Vector rec_const_lo;

        if (n_alg > 0) {
            auto solver = sparse::make_default_solver();
            if (!solver->analyze(Gaa_sp) ||
                !solver->factorize(Gaa_sp)) {
                // a capacitor loop / inductor cut-set: dependent states
                return general();
            }
            // G_aa⁻¹·G_as, one sparse solve per state column.
            DenseMatrix Ginv_Gas(n_alg, n_state);
            {
                Vector rhs(n_alg), sol;
                for (int j = 0; j < n_state; ++j) {
                    rhs.setZero();
                    for (sparse::Matrix::InnerIterator it(Gas_sp, j);
                         it; ++it) {
                        rhs[it.row()] = it.value();
                    }
                    solver->solve(rhs, sol);
                    Ginv_Gas.col(j) = sol;
                }
            }
            Vector Ginv_ba;
            solver->solve(b_a_v, Ginv_ba);
            Schur_G = Gsa_sp * Ginv_Gas - DenseMatrix(Gss_sp);
            Schur_b = Gsa_sp * Ginv_ba - b_s;

            // G_aa⁻¹ itself (dense n_alg×n_alg), one unit solve per
            // column — B and the recovery map both need it, at the
            // ALGEBRAIC columns of the full-width operators.
            DenseMatrix Ginv(n_alg, n_alg);
            {
                Vector rhs = Vector::Zero(n_alg), sol;
                for (int j = 0; j < n_alg; ++j) {
                    rhs[j] = Real{1};
                    solver->solve(rhs, sol);
                    Ginv.col(j) = sol;
                    rhs[j] = Real{0};
                }
            }
            // The rank decision, on the equilibrated block: a cancellation
            // pivot (g − g·g/g of a series resistor closing an inductor
            // cut-set) survives the sparse LU at rounding level and would
            // return a 1/eps eigenvalue. cond₁(Dr·G_aa·Dc) past the general
            // reduction's SVD cut sends the mode there, so the decision does
            // not flip with the last bit of a resistor (DECISIONS, dependent
            // states, rounding fuzz).
            {
                Vector dr = Vector::Zero(n_alg), dc = Vector::Zero(n_alg);
                for (int k = 0; k < Gaa_sp.outerSize(); ++k)
                    for (sparse::Matrix::InnerIterator it(Gaa_sp, k); it; ++it)
                        dr[it.row()] = std::max(dr[it.row()], std::abs(it.value()));
                for (int i = 0; i < n_alg; ++i)
                    dr[i] = dr[i] > Real{0} ? Real{1} / dr[i] : Real{1};
                for (int k = 0; k < Gaa_sp.outerSize(); ++k)
                    for (sparse::Matrix::InnerIterator it(Gaa_sp, k); it; ++it)
                        dc[it.col()] = std::max(dc[it.col()],
                                                std::abs(it.value()) * dr[it.row()]);
                for (int j = 0; j < n_alg; ++j)
                    dc[j] = dc[j] > Real{0} ? Real{1} / dc[j] : Real{1};
                Vector cs = Vector::Zero(n_alg);
                for (int k = 0; k < Gaa_sp.outerSize(); ++k)
                    for (sparse::Matrix::InnerIterator it(Gaa_sp, k); it; ++it)
                        cs[it.col()] += std::abs(it.value()) * dr[it.row()] * dc[it.col()];
                Real inv_norm = Real{0};
                for (int j = 0; j < n_alg; ++j) {
                    Real c = Real{0};
                    for (int i = 0; i < n_alg; ++i)
                        c += std::abs(Ginv(i, j)) / (dc[i] * dr[j]);
                    inv_norm = std::max(inv_norm, c);
                }
                const Real cut = Real{1} / (Real{4} * Real(std::max(n_alg, 16))
                                            * std::numeric_limits<Real>::epsilon());
                if (!(cs.maxCoeff() * inv_norm <= cut)) {
                    return general();
                }
            }
            DenseMatrix Gsa_Ginv = Gsa_sp * Ginv;
            refine_schur_(Gaa_sp, Gas_sp, Gsa_sp, Gss_sp, b_a_v, b_s,
                          [&](const Vector& r, Vector& o) { solver->solve(r, o); },
                          Ginv_Gas, Ginv_ba, Ginv, Schur_G, Schur_b, Gsa_Ginv,
                          &rec_state_lo, &rec_const_lo, &rec_b_lo);
            if (rec_state_lo.size() > 0) {   // scattered to full width, with the map's sign
                const DenseMatrix Xl = std::move(rec_state_lo), Gl = std::move(rec_b_lo);
                const Vector xl = std::move(rec_const_lo);
                rec_state_lo = DenseMatrix::Zero(n_mna, n_state);
                rec_const_lo = Vector::Zero(n_mna);
                rec_b_lo = DenseMatrix::Zero(n_mna, n_mna);
                for (int i = 0; i < n_alg; ++i) {
                    rec_state_lo.row(alg_rows[i]) = -Xl.row(i);
                    rec_const_lo[alg_rows[i]] = -xl[i];
                    for (int j = 0; j < n_alg; ++j) rec_b_lo(alg_rows[i], alg_rows[j]) = -Gl(i, j);
                }
            }
            for (int j = 0; j < n_alg; ++j) {
                B.col(alg_rows[j]) = Gsa_Ginv.col(j);
            }
            for (int i = 0; i < n_state; ++i) {
                B(i, state_rows[i]) -= Real{1};      // − S_state
            }

            // Recovery (v2.0 Phase 3): the algebraic rows of the
            // full-width operators are −G_aa⁻¹·(…); the state rows
            // are the plain scatter already written above.
            for (int i = 0; i < n_alg; ++i) {
                rec_state.row(alg_rows[i]) = -Ginv_Gas.row(i);
                rec_const[alg_rows[i]] = -Ginv_ba[i];
                for (int j = 0; j < n_alg; ++j) {
                    rec_b(alg_rows[i], alg_rows[j]) = -Ginv(i, j);
                }
            }
        } else {
            Schur_G = -DenseMatrix(Gss_sp);
            Schur_b = -b_s;
            for (int i = 0; i < n_state; ++i) {
                B(i, state_rows[i]) = Real{-1};
            }
            // No algebraic block: the full vector IS the scattered
            // state, and sources have nothing left to influence.
        }

        // Apply T^T on the right (the input b is in ORIGINAL coords;
        // the extractor internally transformed b_a via T^T already).
        // The recovery map needs T on BOTH sides: Tᵀ folds b_extra
        // into transformed coordinates, T folds the reconstructed
        // vector back out — x_original = T·y.
        if (!t_is_identity) {
            B = B * T.transpose();
            if (rec_state_lo.size() > 0) {
                const DenseMatrix Tt = T.transpose(), Z = T * rec_b;
                const DenseMatrix Z_lo = product_lo_(T, nullptr, rec_b, &rec_b_lo, Z);
                const DenseMatrix rb_new = T * rec_b * T.transpose();
                rec_state_lo = product_lo_(T, nullptr, rec_state, &rec_state_lo, T * rec_state);
                const DenseMatrix rc_m = rec_const, rc_lo_m = rec_const_lo, rc_new = T * rec_const;
                rec_const_lo = product_lo_(T, nullptr, rc_m, &rc_lo_m, rc_new).col(0);
                rec_b_lo = product_lo_(Z, &Z_lo, Tt, nullptr, rb_new);
            }
            rec_state = T * rec_state;
            rec_const = T * rec_const;
            rec_b     = T * rec_b * T.transpose();
        }

        // ---------------------------------------------------------
        // Step 7: apply M_ss^{-1}. M_ss is DIAGONAL: +C for caps,
        // -L for inductors — which is exactly why coupled windings
        // must be rejected first.
        //
        // A transformer contributes OFF-DIAGONAL -M terms between
        // the two winding rows of M_ss. The per-row scaling below
        // cannot represent them, so it would silently return
        // dynamics computed as if M = 0: a flyback's LTI poles
        // would come back mutual-free, plausible and wrong, and the
        // DSED bridge consumes this result without any signal.
        // Reject loudly instead — the same stance as the inductor-
        // cycle guard above (audit finding MDYN-DEAD / F5, raised by
        // the Phase-1 review). Supporting coupled windings needs a
        // real M_ss solve rather than row scaling, which is Phase-2
        // work, not something to fake here.
        // Gate on ACTUAL mutual inductance, not on the mere
        // presence of a registered coupling: `add_transformer(...,
        // k = 0)` is a documented way to model two independent
        // windings, and there M really is 0, the mass matrix really
        // is diagonal, and the extraction is exact. Rejecting it
        // would be a false positive whose message ("would silently
        // return dynamics computed as if the coupling were absent")
        // is itself untrue for that circuit.
        // Coupled windings (k != 0): the inductor block of M_ss is the
        // full inductance matrix Lmat (L_ii self, L_ij = M, the same
        // −2L / −2M pair assemble.hpp stamps into C), applied as a
        // solve −Lmat⁻¹ on the inductor rows. Without coupling the
        // per-row scaling below is kept unchanged (bit identity).
        DenseMatrix Lmat;
        for (const auto& tc : pool_.transformer_couplings()) {
            const Real M = models::TwoWindingTransformer::
                mutual_inductance(tc.params);
            if (M == Real{0}) continue;      // k = 0: independent windings
            const auto row_of = [&](Index branch_id) {
                const Index bv =
                    pool_.branch_var_id_for_inductor(branch_id, graph_);
                for (int i = 0; i < n_ind; ++i)
                    if (inds[i].branch_var == bv) return i;
                throw std::runtime_error(
                    "compute_lti_state_space: a coupled winding is not "
                    "a linear inductor state.");
            };
            if (Lmat.size() == 0) {
                Lmat = DenseMatrix::Zero(n_ind, n_ind);
                for (int i = 0; i < n_ind; ++i) Lmat(i, i) = inds[i].L;
            }
            const int p = row_of(tc.primary_branch_id);
            const int s = row_of(tc.secondary_branch_id);
            Lmat(p, s) += M;
            Lmat(s, p) += M;
        }
        // ---------------------------------------------------------
        DenseMatrix A = Schur_G;
        Vector b_reduced = Schur_b;
        for (int i = 0; i < n_cap; ++i) {
            const Real inv = Real{1} / caps[i].C;
            A.row(i) *= inv;
            b_reduced(i) *= inv;
            B.row(i) *= inv;
        }
        if (Lmat.size() == 0) {
            for (int i = 0; i < n_ind; ++i) {
                const Real inv = Real{-1} / inds[i].L;
                A.row(n_cap + i) *= inv;
                b_reduced(n_cap + i) *= inv;
                B.row(n_cap + i) *= inv;
            }
        } else {
            // Positive definite or refused: |k| = 1 makes Lmat singular
            // (the winding currents are then not independent states).
            Eigen::LLT<DenseMatrix> llt(Lmat);
            const Real lmax = Lmat.diagonal().cwiseAbs().maxCoeff();
            if (llt.info() != Eigen::Success
                || llt.matrixL().toDenseMatrix().diagonal().minCoeff()
                       <= Real{1e-6} * std::sqrt(lmax)) {
                throw_coupling_not_pd_();
            }
            A.middleRows(n_cap, n_ind) =
                -llt.solve(DenseMatrix(A.middleRows(n_cap, n_ind)));
            b_reduced.segment(n_cap, n_ind) =
                -llt.solve(Vector(b_reduced.segment(n_cap, n_ind)));
            B.middleRows(n_cap, n_ind) =
                -llt.solve(DenseMatrix(B.middleRows(n_cap, n_ind)));
        }

        // the states by their devices, as the general reduction names them (a start
        // record of a structural mode said 'x0')
        std::vector<std::string> labels;
        for (const Index r : state_rows) labels.push_back(record_label_(r));
        return ContinuousLTI{
            std::move(A),
            std::move(b_reduced),
            std::move(state_rows),
            std::move(state_is_cap),
            std::move(B),
            std::move(rec_state),
            std::move(rec_const),
            std::move(rec_b),
            [&] {
                std::vector<Real> m;
                for (const auto& c : caps) m.push_back(c.C);
                for (const auto& i : inds) m.push_back(i.L);
                return m;
            }(),
            {}, {},   // no constraint on a structural mode
            // the energy weight with the mutual terms, for dsed's jump records
            // (W = ½xᵀEx); empty without coupling, where diag(C, L) is exact
            [&] {
                DenseMatrix E;
                if (Lmat.size() == 0) return E;
                E = DenseMatrix::Zero(n_state, n_state);
                for (int i = 0; i < n_cap; ++i) E(i, i) = caps[i].C;
                E.bottomRightCorner(n_ind, n_ind) = Lmat;
                return E;
            }(),
            {}, std::move(labels),
            std::move(rec_state_lo), std::move(rec_const_lo), std::move(rec_b_lo),
        };
    }

    /// Number of segments currently cached. In eager mode this
    /// is `2^N` after `build()`; in lazy mode it grows as
    /// `solve(mask, ...)` calls populate the cache.
    ///
    /// Like `segment_cache_bytes()`, this reads a container that
    /// lazy builds and budget evictions mutate; sample it BETWEEN
    /// runs, not from a monitor thread during a GIL-released run.
    /// add-complementarity-mode-selection D10 (DECISIONS F14): the exact
    /// engine's opt-in. Masks with a gauge island (refused `floating_node`
    /// without it) get a gauge pin; every other mask is untouched.
    /// Only a circuit that can have one is opted in: an island's bounds are OFF
    /// branch-form diodes with g_off = 0 (a leaky OFF diode is a path to ground).
    /// Every other circuit keeps the plain path: no per-mode or per-event query.
    void enable_gauge_islands() {
        for (Index b = 0; b < graph_.num_branches() && !gauge_islands_; ++b)
            gauge_islands_ = pool_.is_registered(b)
                             && pool_.kind_of(b) == DevicePool::StoredKind::Diode
                             && pool_.is_branch_form(b) && pool_.diode_params(b).g_off == Real{0};
    }

    [[nodiscard]] bool gauge_islands_enabled() const noexcept { return gauge_islands_; }

    /// The gauge islands of `mask` (empty unless enabled).
    [[nodiscard]] const std::vector<GaugeIsland>&
    gauge_islands(const topology::SwitchStateMask& mask) const {
        static const std::vector<GaugeIsland> none;
        if (!gauge_islands_ || pool_.num_branch_switches() == 0) return none;
        if (!gauge_chk_)
            gauge_chk_ = std::make_unique<BranchStructureChecker>(graph_, pool_, "dsed", true);
        if (!gauge_chk_->active()) return none;
        return gauge_chk_->check(mask, true).gauges;
    }

    [[nodiscard]] Size num_built_segments() const noexcept {
        return segments_.size();
    }

    [[nodiscard]] Size num_segments() const noexcept {
        return segments_.size();
    }

    /// Multi-dt solve (Layer 4 V7; REWORKED in v2.0 Phase 1 —
    /// audit finding `alt-dt-cache-unbounded-factorization`).
    /// Solves with a dt that MAY be different from the primary
    /// `this->dt()`.
    ///
    /// The v1.x implementation kept a map keyed by EXACT Real dt
    /// of full per-mask segment maps: every event-interpolated dt
    /// from sub-step bisection (a continuous value, distinct for
    /// essentially every commutation) permanently retained a full
    /// analyze+factorize'd segment — unbounded memory AND two full
    /// symbolic analyses per event.
    ///
    /// Now: a byte-budgeted LRU of reusable
    /// EVENT SOLVERS. Each entry stores the mask's (G, C, b) split
    /// (`J(dt) = G + (1/dt)·C`, see `assemble_segment_split`) and a
    /// solver analyzed ONCE — a dt change is a value re-combine +
    /// numeric `factorize()` on the shared pattern (the sparsity
    /// pattern is dt-invariant). No dt-keyed storage exists at all.
    ///
    /// When `dt == this->dt()`, delegates to the primary
    /// `solve(mask, b_extra, x)` (same fast path, bit-identical).
    void solve_at(const topology::SwitchStateMask& mask,
                   Real dt,
                   const Vector& b_extra,
                   Vector& x) const {
        if (dt == dt_) {
            solve(mask, b_extra, x);
            return;
        }
        const std::uint64_t tick =
            lru_clock_.fetch_add(1, std::memory_order_relaxed) + 1;
        auto it = event_entries_.find(mask);
        if (it != event_entries_.end() &&
            it->second.analyzed_dynamic != (dt > Real{0})) {
            // Regime change (dynamic <-> static): different sparsity
            // pattern, so the cached symbolic analysis no longer
            // applies. Drop the entry and rebuild rather than
            // refactorizing onto a mismatched analysis.
            event_entries_.erase(it);
            it = event_entries_.end();
        }
        if (it == event_entries_.end()) {
            // Fresh mask. NOTE the ordering: eviction happens just
            // before the emplace, AFTER every step that can throw.
            // Evicting first would sacrifice a healthy, analyzed and
            // factorized event solver and then throw on a singular
            // new mask, leaving the table one entry poorer for
            // nothing (adversarial-review finding F6-c).
            EventEntry e;
            {
                sparse::Matrix G, C;
                asm_.split(graph_, pool_, mask, G, C, e.b_constant);
                if (dt > Real{0}) {
                    asm_.combine(G, C, dt, e.J);   // = G + (1/dt)·C
                    asm_.scatter(G, C, e.gs, e.cs);
                } else {
                    Vector b_unused;
                    asm_.assemble(graph_, pool_, mask, Real{0}, e.J,
                                  b_unused);
                }
            }
            e.solver = sparse::make_default_solver(
                pool_.state_size(graph_), sparse::Backend::Auto);
            if (pivot_nominal_) e.solver->set_pivot_nominal(pivot_nominal_);   // undeclared: one test
            const sparse::Matrix& J = e.J;
            if (!analyze_shared_(*e.solver, J, dt > Real{0})) {
                throw SingularError(std::format(
                    "PwlStateSpaceCache::solve_at: analyze failed "
                    "(structurally singular) for mask {} (dt={}){}",
                    mask.to_string(), dt,
                    explain_singular(graph_, pool_, J,
                                      e.solver.get())));
            }
            if (!e.solver->factorize(J)) {
                throw SingularError(std::format(
                    "PwlStateSpaceCache::solve_at: factorize failed "
                    "(numerically singular) for mask {} (dt={}){}",
                    mask.to_string(), dt,
                    explain_singular(graph_, pool_, J,
                                      e.solver.get())));
            }
            e.current_dt       = dt;
            e.touch(tick);
            e.analyzed_dynamic = (dt > Real{0});
            // Everything that can throw is behind us; NOW make room
            // (update-trbdf2-factor-reuse: the segment byte budget,
            // accounted separately for this table; the incoming entry
            // is always inserted).
            if (segment_budget_bytes_ > 0) {
                const std::size_t incoming = e.approx_bytes();
                std::size_t resident = 0;
                for (const auto& [m, other] : event_entries_) {
                    resident += other.approx_bytes();
                }
                while (!event_entries_.empty() &&
                       resident + incoming > segment_budget_bytes_) {
                    resident -= evict_lru_event_entry_();
                    event_evictions_.fetch_add(
                        1, std::memory_order_relaxed);
                }
            }
            it = event_entries_.emplace(mask, std::move(e)).first;
            event_builds_.fetch_add(1, std::memory_order_relaxed);
        } else if (it->second.current_dt != dt) {
            // Known mask, new dt: numeric refactor on the SAME
            // symbolic analysis (pattern is dt-invariant).
            EventEntry& e = it->second;
            if (dt > Real{0}) {
                // In place on the entry's own J: no allocation.
                SegmentAssembler::combine_scattered(e.gs, e.cs, dt, e.J);
            } else {
                Vector b_unused;
                asm_.assemble(graph_, pool_, mask, Real{0}, e.J, b_unused);
            }
            const sparse::Matrix& J = e.J;
            if (!e.solver->factorize(J)) {
                // The solver destroys its previous factor up-front,
                // so the entry can no longer serve ANY dt — erase it
                // before throwing (adversarial-review finding
                // EVT-STALE-FACTOR: keeping it resident with the old
                // current_dt made a later solve_at at the previously
                // WORKING dt hit the reuse branch and die with
                // logic_error instead of transparently rebuilding).
                // Message first: `J` lives in the entry erased below.
                std::string msg = std::format(
                    "PwlStateSpaceCache::solve_at: refactorize "
                    "failed (numerically singular) for mask {} "
                    "(dt={}){}", mask.to_string(), dt,
                    explain_singular(graph_, pool_, J, nullptr));
                event_entries_.erase(it);
                throw std::runtime_error(msg);
            }
            e.current_dt = dt;
            e.touch(tick);
            event_refactors_.fetch_add(1, std::memory_order_relaxed);
        } else {
            it->second.touch(tick);
            event_hits_.fetch_add(1, std::memory_order_relaxed);
        }
        const EventEntry& e = it->second;
        e.solver->solve_neg_sum(e.b_constant, b_extra, x);
    }

    /// The resident factor `solve_at(mask, dt, …)` just used, read-only: no
    /// build, no refactor, no LRU touch (add-parameter-sensitivities 5.5:
    /// the sensitivity solve adds no factorization and moves no eviction).
    /// Throws std::logic_error when none is resident at that dt.
    [[nodiscard]] const sparse::DirectSolver& resident_factor(
        const topology::SwitchStateMask& mask, Real dt) const {
        if (dt == dt_) {
            const auto it = segments_.find(mask);
            if (it != segments_.end() && it->second.solver) return *it->second.solver;
        } else {
            const auto it = event_entries_.find(mask);
            if (it != event_entries_.end() && it->second.current_dt == dt
                && it->second.solver) {
                return *it->second.solver;
            }
        }
        throw std::logic_error(std::format(
            "PwlStateSpaceCache::resident_factor: no factor resident for mask "
            "{} at dt = {}", mask.to_string(), dt));
    }

    /// An out-of-band event table: the restart rule's right-limit solves
    /// (F-SB-1, run_transient's event_right_limit) take another dt at every
    /// event; swapped in around them they leave the run's event factors and
    /// counters exactly as its own solves make them. Call twice (in, out).
    void swap_aux_events() const {
        event_entries_.swap(aux_event_entries_);
        std::atomic<std::uint64_t>* c[4] = {&event_hits_, &event_refactors_,
                                            &event_builds_, &event_evictions_};
        for (int i = 0; i < 4; ++i) {
            const std::uint64_t v = c[i]->load(std::memory_order_relaxed);
            c[i]->store(aux_counters_[i], std::memory_order_relaxed);
            aux_counters_[i] = v;
        }
    }

    /// Two more out-of-band tables for the right limit's extrapolation solves at
    /// 4ε and 2ε (`k` = 0, 1), swapped in around them inside swap_aux_events: each
    /// keeps its own dt per mask, so no table refactors at every event (the counters
    /// stay the ones swapped in). Call twice (in, out).
    void swap_aux_rich(int k) const {
        event_entries_.swap(aux_rich_entries_[static_cast<std::size_t>(k)]);
    }

    /// Any factor of `mask` resident now (the event entry's, else the
    /// segment's at the cache dt), read-only like `resident_factor`; its dt
    /// in `dt_out`. nullptr when none is (add-parameter-sensitivities 6.3:
    /// an interpolated landing made no solve of its own).
    /// A factor of `mask`'s matrix at `dt` that no cache entry holds (nullptr when singular):
    /// a sensitivity stage at a dt the engine solved but no longer keeps resident.
    [[nodiscard]] std::unique_ptr<sparse::DirectSolver> standalone_factor(
        const topology::SwitchStateMask& mask, Real dt) {
        auto r = try_make_segment(mask, dt);
        return r ? std::move(r->solver) : nullptr;
    }

    [[nodiscard]] const sparse::DirectSolver* any_resident_factor(
        const topology::SwitchStateMask& mask, Real& dt_out) const {
        if (const auto it = event_entries_.find(mask);
            it != event_entries_.end() && it->second.solver) {
            dt_out = it->second.current_dt;
            return it->second.solver.get();
        }
        if (const auto it = segments_.find(mask); it != segments_.end() && it->second.solver) {
            dt_out = dt_;
            return it->second.solver.get();
        }
        return nullptr;
    }

    /// Number of event-solver entries currently resident (bounded by
    /// the byte budget, see `set_segment_budget_bytes`). Same sampling
    /// caveat as
    /// `num_built_segments()` — `solve_at` mutates this container.
    [[nodiscard]] Size num_event_entries() const noexcept {
        return event_entries_.size();
    }

    /// The matrix and constant vector behind the resident `solve_at`
    /// factor of (mask, dt), or nullptr when none is resident at that dt.
    /// Values equal `SegmentAssembler::assemble(mask, dt)`: TR-BDF2's
    /// round-off bounds read |J| here instead of re-assembling.
    [[nodiscard]] const sparse::Matrix* resident_event_matrix(
        const topology::SwitchStateMask& mask, Real dt,
        const Vector** b_constant,
        const sparse::DirectSolver** factor = nullptr) const noexcept {
        const auto it = event_entries_.find(mask);
        if (dt == dt_ || it == event_entries_.end()
            || it->second.current_dt != dt) {
            return nullptr;
        }
        *b_constant = &it->second.b_constant;
        if (factor) *factor = it->second.solver.get();   // one lookup for both
        return &it->second.J;
    }

    /// Number of DISTINCT dt values currently loaded across the
    /// event-solver entries. (v2.0 Phase 1: an entry holds ONE
    /// factor at its most recent dt — dt values are no longer
    /// accumulated, so this is at most `num_event_entries()`.)
    [[nodiscard]] Size num_alt_dt_values() const noexcept {
        std::set<Real> dts;
        for (const auto& [mask, e] : event_entries_) {
            dts.insert(e.current_dt);
        }
        return static_cast<Size>(dts.size());
    }

    /// Number of event-solver entries whose CURRENT factor is at
    /// the given dt (0 if none).
    [[nodiscard]] Size num_alt_segments_at(Real dt) const noexcept {
        Size n = 0;
        for (const auto& [mask, e] : event_entries_) {
            if (e.current_dt == dt) ++n;
        }
        return n;
    }

    // -------------------------------------------------------------------------
    // Layer 4 V8 — rank-1 cache update fast path
    // (openspec/changes/archive/2026-05-24-add-pwl-rank1-update)
    // -------------------------------------------------------------------------
    //
    // `solve_rank1` maintains its OWN sliding factorisation that is updated
    // incrementally across consecutive calls: on a single-bit Gray-code mask
    // flip AND a partial-refactor-capable backend (e.g. KLU), it calls
    // `DirectSolver::partial_refactor` to update the factor in O(path)
    // instead of O(nnz·log n) full refactorisation. Multi-bit flips,
    // unsupported backends, numerical singularities, and first-encounter
    // masks all fall back transparently to the same `factorize` cost the
    // existing `solve` path would pay.
    //
    // The sliding solver is INDEPENDENT of the per-mask `segments_` map
    // populated by `build` / `build_lazy` / `solve`. The two paths are
    // orthogonal:
    //   * `solve(mask)`       — best for sequences that revisit a small set
    //                           of masks (cache hit on revisit).
    //   * `solve_rank1(mask)` — best for sequences that march through many
    //                           single-bit-adjacent masks (2^N too large for
    //                           the per-mask cache to help).
    //
    // Per the proposal:
    //   * Backend without `partial_refactor` support → silent fallback to
    //     full re-factor; `metrics().fallbacks` increments.
    //   * `partial_refactor` returning false (numerical singularity) →
    //     silent fallback to full re-factor; `metrics().fallbacks`
    //     increments.
    //   * Multi-bit flip OR first call → full re-factor; the existing
    //     full path; `metrics().full_refactor_hits` increments.
    //   * Single-bit flip with partial-refactor success →
    //     `metrics().rank1_hits` increments.

    /// Rank-1 sliding-solver entry point. Builds J for `mask`, then either
    /// reuses, partial-refactors, or full-refactors the cached factor as
    /// the mask diff vs the previous call dictates. Falls back
    /// transparently on any unsupported / failed partial-refactor.
    ///
    /// Requires `build(dt)` or `build_lazy(dt)` to have been called first
    /// (to set `dt_`). Throws `std::runtime_error` on initial-factorize
    /// numerical singularity.
    void solve_rank1(const topology::SwitchStateMask& mask,
                      const Vector& b_extra,
                      Vector& x) const {
        // Template assembly: no structure is built after the cache's
        // first assembly of this regime (update-linear-time-assembly).
        sparse::Matrix J;
        Vector b;
        asm_.assemble(graph_, pool_, mask, dt_, J, b);

        if (!rank1_initialized_) {
            // First call: fresh analyze + factorize on a new solver
            // picked by the factory. Backend hint defaults to
            // Backend::Auto (which currently falls through to
            // SparseLuSolver — the Pulsim native LU lands in a
            // follow-up, see openspec/changes/archive/2026-11-30-replace-klu-with-pulsim-sparse-lu/).
            // The caller may override via set_rank1_backend(...).
            rank1_solver_ = sparse::make_default_solver(
                pool_.state_size(graph_), rank1_backend_hint_);
            if (pivot_nominal_) rank1_solver_->set_pivot_nominal(pivot_nominal_);
            if (!analyze_shared_(*rank1_solver_, J, dt_ > Real{0})) {
                throw SingularError(std::format(
                    "PwlStateSpaceCache::solve_rank1: initial analyze "
                    "failed (structurally singular) for mask {}",
                    mask.to_string()));
            }
            if (!rank1_solver_->factorize(J)) {
                throw SingularError(std::format(
                    "PwlStateSpaceCache::solve_rank1: initial factorize "
                    "failed (numerically singular) for mask {} (dt={})",
                    mask.to_string(), dt_));
            }
            rank1_b_constant_ = b;
            rank1_mask_       = mask;
            rank1_initialized_ = true;
            full_refactor_hits_.fetch_add(1, std::memory_order_relaxed);
        } else if (mask == rank1_mask_) {
            // No mask change — solver still valid, just refresh b_constant
            // in case time-varying sources updated their baseline.
            rank1_b_constant_ = b;
            rank1_hits_.fetch_add(1, std::memory_order_relaxed);
        } else {
            // Mask changed: decide partial vs full refactor.
            //
            // v1.4.0 (openspec/changes/add-generalised-path-refactor Part A):
            // multi-bit flips are no longer unconditionally routed to
            // full factorize. Instead we compute the affected columns for
            // EVERY toggled bit (deduplicated), query the solver for the
            // would-be path length, and:
            //   - if path-length / n ≤ MAX_PATH_LENGTH_RATIO → try
            //     partial_refactor on the multi-column changed set
            //   - else → fall back to full factorize (path-based wouldn't
            //     be cheaper anyway)
            const int pop = static_cast<int>(
                mask.hamming_distance(rank1_mask_));

            const auto changed_cols =
                compute_changed_columns_(rank1_mask_, mask);
            const std::span<const Index> changed_cols_span{
                changed_cols.data(), changed_cols.size()};

            const bool can_try_partial =
                rank1_solver_->supports_partial_refactor();
            // Routing rule per
            // `openspec/changes/add-generalised-path-refactor`
            // §pwl-rank1-update spec:
            //   * pop == 1 (single-bit, v1.3.0 case) — always try
            //     partial_refactor when the backend supports it. The
            //     captured microbench shows 100% success rate on
            //     single-bit Gray-code flips; the path is always
            //     short. No ratio gate needed.
            //   * pop >= 2 (multi-bit, v1.4.0 NEW) — query
            //     partial_refactor_count_path() and skip the
            //     path-based attempt only when the union path covers
            //     > MAX_PATH_LENGTH_RATIO of the columns (where
            //     path-based wouldn't save work vs a fresh factorise).
            // Branch form (add-branch-form-ideal-switch D2): a flip swaps
            // (s, a) between 1 and -g_off and (s, s) between -R_on and 1;
            // the path refactor keeps the old pivot order and lands on a
            // g_off-sized pivot (|x - x_ref| = 1.3e4 on the 16-mask bridge).
            // Refactor in full there; the conductance form is unchanged.
            bool try_path = can_try_partial && pool_.num_branch_switches() == 0;
            if (try_path && pop > 1) {
                const Index n_state = static_cast<Index>(
                    pool_.state_size(graph_));
                const Index path_len =
                    rank1_solver_->partial_refactor_count_path(
                        changed_cols_span);
                const Real path_ratio = n_state > 0
                    ? (static_cast<Real>(path_len) /
                       static_cast<Real>(n_state))
                    : Real{1};
                try_path = (path_ratio <= sparse::MAX_PATH_LENGTH_RATIO);
            }

            bool refactored_via_partial = false;
            if (try_path) {
                refactored_via_partial = rank1_solver_->partial_refactor(
                    J, changed_cols_span);
            }

            if (refactored_via_partial) {
                rank1_b_constant_ = b;
                rank1_mask_       = mask;
                if (pop == 1) {
                    rank1_hits_.fetch_add(1, std::memory_order_relaxed);
                } else {
                    multi_bit_rank1_hits_.fetch_add(
                        1, std::memory_order_relaxed);
                }
            } else {
                // Full refactor on the same symbolic. The sparsity pattern
                // is identical across all switch states (only conductance
                // values change), so analyze() does NOT need to re-run.
                if (!rank1_solver_->factorize(J)) {
                    throw SingularError(std::format(
                        "PwlStateSpaceCache::solve_rank1: full refactor "
                        "fallback failed (numerically singular) for mask "
                        "{} (dt={})",
                        mask.to_string(), dt_));
                }
                rank1_b_constant_ = b;
                rank1_mask_       = mask;
                if (try_path) {
                    // partial_refactor was attempted and returned false
                    // (numerical/pivot fault) — fall back.
                    fallbacks_.fetch_add(1, std::memory_order_relaxed);
                } else {
                    // Either the backend can't do partial OR the path
                    // ratio was above MAX_PATH_LENGTH_RATIO → didn't
                    // even try. Counted under full_refactor_hits, not
                    // fallbacks (the "didn't try" vs "tried and failed"
                    // distinction matters for diagnostics).
                    full_refactor_hits_.fetch_add(
                        1, std::memory_order_relaxed);
                }
            }
        }

        rank1_solver_->solve_neg_sum(rank1_b_constant_, b_extra, x);
    }

    /// Override the backend `solve_rank1` uses for its sliding solver.
    /// By default `solve_rank1` calls
    /// `make_default_solver(state_size, Backend::Auto)`. Call this
    /// before the first `solve_rank1` to force a specific backend —
    /// e.g. `Backend::Pulsim` for benchmarks that want the path-based
    /// partial-refactor path (once
    /// openspec/changes/archive/2026-11-30-replace-klu-with-pulsim-sparse-lu/ Sections 2-5
    /// land), or `Backend::Eigen` to force the Eigen::SparseLU
    /// fallback path for measurement.
    ///
    /// No-op once `solve_rank1` has been called — the solver has
    /// already been constructed.
    void set_rank1_backend(sparse::Backend hint) noexcept {
        if (!rank1_initialized_) {
            rank1_backend_hint_ = hint;
        }
    }

    /// Share symbolic analyses with every cache given the same plan
    /// (`ir::Circuit::symbolic_plan()`: all circuits of one structure).
    /// Set before the first factorisation.
    void share_symbolic(std::shared_ptr<SymbolicPlan> plan) noexcept {
        plan_ = std::move(plan);
    }

    /// add-variable-nominal-and-units 4.1: the declared nominals of the rows (rho) and the
    /// unknowns (nu) for the factors' singular-pivot test (sparse::PivotNominal). Set before
    /// the first factorisation (a factor built earlier keeps the absolute test); empty spans
    /// clear it.
    void set_pivot_nominal(std::span<const Real> rho, std::span<const Real> nu) {
        if (rho.empty() || rho.size() != nu.size()) { pivot_nominal_.reset(); return; }
        pivot_nominal_ = std::make_shared<const sparse::PivotNominal>(sparse::PivotNominal{
            std::vector<Real>(rho.begin(), rho.end()), std::vector<Real>(nu.begin(), nu.end())});
    }

    /// Snapshot the rank-1 telemetry counters. Read-only from outside;
    /// monotonic across the cache's lifetime.
    [[nodiscard]] CacheMetrics metrics() const noexcept {
        return {
            .rank1_hits = rank1_hits_.load(
                std::memory_order_relaxed),
            .multi_bit_rank1_hits = multi_bit_rank1_hits_.load(
                std::memory_order_relaxed),
            .full_refactor_hits = full_refactor_hits_.load(
                std::memory_order_relaxed),
            .fallbacks = fallbacks_.load(
                std::memory_order_relaxed),
            .segment_evictions = segment_evictions_.load(
                std::memory_order_relaxed),
            .event_hits = event_hits_.load(
                std::memory_order_relaxed),
            .event_refactors = event_refactors_.load(
                std::memory_order_relaxed),
            .event_builds = event_builds_.load(
                std::memory_order_relaxed),
            .event_evictions = event_evictions_.load(
                std::memory_order_relaxed),
            .structure_builds = asm_.structure_builds(),
            .symbolic_analyses = symbolic_analyses_.load(
                std::memory_order_relaxed),
            .symbolic_fallbacks = symbolic_fallbacks_.load(
                std::memory_order_relaxed),
        };
    }

    // -------------------------------------------------------------
    // v2.0 Phase 1 — lazy segment cache byte budget (audit finding
    // `no-mode-cache-eviction`).
    //
    // In LAZY mode, once the estimated resident bytes of the
    // per-mask segment cache would exceed the budget, the least-
    // recently-solved segment is evicted before a new one is
    // inserted. Re-visiting an evicted mask transparently rebuilds
    // it (one assemble + factorize — the lazy path's normal first-
    // visit cost). Eviction happens ONLY when a new segment is
    // built, never on a cache hit. Reference contract: callers must
    // not hold `lookup()` references across cache-MUTATING calls —
    // a lazy insert reallocates under the flat_map Dictionary
    // config, and eviction additionally erases under either config
    // — and every in-repo caller (run_transient's Newton path
    // included) consumes its reference before the next cache call.
    //
    // The event-solver entries (`solve_at`) are bounded by the same
    // budget, accounted separately (update-trbdf2-factor-reuse), in
    // eager and lazy mode alike.
    //
    // Eager `build()` mode never evicts: pre-building all 2^N
    // factors is an explicit caller decision, and the eager
    // `lookup()` contract ("throws if the mask wasn't pre-built")
    // cannot survive eviction.
    // -------------------------------------------------------------

    /// Default lazy-cache budget: 1 GiB — far above any realistic
    /// visited-mode working set (hundreds of large-circuit factors),
    /// while bounding a week-long mode-random-walk run.
    static constexpr std::size_t kDefaultSegmentBudgetBytes =
        std::size_t{1} << 30;

    /// Set the lazy segment cache budget in bytes. `0` disables
    /// eviction entirely (the pre-v2.0 unbounded behaviour).
    void set_segment_budget_bytes(std::size_t bytes) noexcept {
        segment_budget_bytes_ = bytes;
    }

    [[nodiscard]] std::size_t segment_budget_bytes() const noexcept {
        return segment_budget_bytes_;
    }

    /// Estimated resident bytes of the per-mask segment cache
    /// (assembled J + b + numeric LU factors per segment). An
    /// ESTIMATE for budget arithmetic, not an allocator audit.
    ///
    /// NOT SAFE to call while a simulation is running on this same
    /// cache from another thread: it walks `segments_`, which lazy
    /// builds and budget evictions mutate (the Dictionary is a
    /// flat_map, so an erase shifts the underlying vector and
    /// invalidates iterators). Sample it between runs. The
    /// `metrics()` counters are individually atomic and MAY be
    /// sampled live — though the fields are loaded independently,
    /// so a mid-run sample is not a consistent snapshot and the
    /// documented sum invariants can appear violated in flight.
    [[nodiscard]] std::size_t segment_cache_bytes() const noexcept {
        std::size_t total = 0;
        for (const auto& [mask, seg] : segments_) {
            total += seg.approx_bytes();
        }
        return total;
    }

    // -------------------------------------------------------------------------
    // v1.4.0 Part B — parametric refactor for sweep / Monte Carlo workloads
    // -------------------------------------------------------------------------
    //
    // Pushes a batch of `(branch_id, new_value)` updates into the pool,
    // then walks every active mask in `segments_` (or just the
    // rank-1 sliding solver's mask, per `mode`) and re-stamps + path-
    // refactors each cached segment at the minimum column set.
    //
    // The key win vs the legacy "build_lazy + sweep" pattern: we
    // **reuse the symbolic factorization** (`analyze`) and the
    // **majority of L+U entries** across sweep points. Only the
    // columns of J that depend on the changed parameters need re-
    // elimination, and only via the etree path of those columns.
    //
    // Result invariant: `path_refactor_hits + fallback_hits ==
    //                    masks_processed`.
    //
    // Numerical contract: post-refactor `solve(mask, ...)` matches a
    // fresh `analyze + factorize + solve` on the updated pool within
    // 1e-10 (the same tolerance the multi-bit path-union gate
    // enforces).
    //
    // Pre-conditions:
    //   * `build(...)` or `build_lazy(...)` has been called.
    //   * Every `updates[i].branch_id` is a registered device whose
    //     kind matches the `update_*` mutator semantics (Resistor,
    //     Inductor, Capacitor, VoltageSource). Other kinds silently
    //     fall back to full-rebuild for every affected mask.
    //   * Topology is unchanged (graph node/branch structure intact).
    //     Updating values of a switch is not supported; switches are
    //     toggled via the mask, not via parametric refactor.
    [[nodiscard]] ParametricRefactorResult refactor_parametric(
        std::span<const ParametricUpdate> updates,
        ParametricRefactorMode mode = ParametricRefactorMode::AllActive) {
        ParametricRefactorResult result;
        const auto t0 = std::chrono::steady_clock::now();

        if (updates.empty()) {
            // No-op: change nothing, including the event entries —
            // dropping them here would make a documented no-op cost
            // 8 re-analyses on the next commutation
            // (adversarial-review finding F3-tests).
            const auto t1 = std::chrono::steady_clock::now();
            result.wall_time_us =
                std::chrono::duration<double, std::micro>(t1 - t0).count();
            return result;
        }

        // v2.0 Phase 1: parameter updates invalidate the event
        // entries' (G, C, b) snapshots. Drop them — the next
        // solve_at rebuilds from the updated pool. (The v1.x aux
        // cache silently kept STALE factors here.)
        event_entries_.clear();
        aux_event_entries_.clear();
        for (auto& t : aux_rich_entries_) t.clear();

        // 1. Push the updates into the pool. Each `update_*` mutator
        //    dispatches on the stored device kind; mismatched kinds
        //    throw std::out_of_range which propagates to the caller.
        for (const auto& upd : updates) {
            apply_parametric_update_(upd);
        }

        // 2. Build the deduplicated union of columns affected by the
        //    parameter changes. An empty affected-cols set on any
        //    branch (e.g. VoltageSource — RHS-only) means that
        //    branch's change doesn't touch J; only b_constant needs
        //    re-stamping, which happens during the per-segment
        //    re-assemble step inside refactor_one_parametric_.
        std::set<Index> affected_cols_set;
        for (const auto& upd : updates) {
            const auto cols =
                pool_.columns_affected_by_branch(upd.branch_id, graph_);
            for (Index c : cols) affected_cols_set.insert(c);
        }

        const std::vector<Index> affected_cols(
            affected_cols_set.begin(), affected_cols_set.end());
        const std::span<const Index> affected_cols_span{
            affected_cols.data(), affected_cols.size()};

        // 3. Pick which segments to process.
        std::vector<topology::SwitchStateMask> masks_to_process;
        if (mode == ParametricRefactorMode::CurrentOnly) {
            if (rank1_initialized_) {
                masks_to_process.push_back(rank1_mask_);
            }
        } else {
            // AllActive — every cached primary segment AND, if the
            // rank-1 sliding solver is in use, its mask too.
            masks_to_process.reserve(segments_.size() +
                                      (rank1_initialized_ ? 1 : 0));
            for (const auto& [m, _seg] : segments_) {
                masks_to_process.push_back(m);
            }
            if (rank1_initialized_) {
                // Avoid double-processing if the rank-1 mask is also
                // in segments_ (e.g. the user did a mixed
                // solve + solve_rank1 workflow).
                if (std::find(masks_to_process.begin(),
                              masks_to_process.end(),
                              rank1_mask_) == masks_to_process.end()) {
                    masks_to_process.push_back(rank1_mask_);
                }
            }
        }

        // 4. For each selected mask, re-assemble J + b at the new
        //    pool values, then path-refactor (or fall back to full
        //    factorize when the path covers > MAX_PATH_LENGTH_RATIO
        //    of n, or when the backend doesn't support partial_refactor).
        for (const auto& mask : masks_to_process) {
            ++result.masks_processed;
            if (refactor_one_parametric_(mask, affected_cols_span)) {
                ++result.path_refactor_hits;
            } else {
                ++result.fallback_hits;
            }
        }

        const auto t1 = std::chrono::steady_clock::now();
        result.wall_time_us =
            std::chrono::duration<double, std::micro>(t1 - t0).count();
        return result;
    }

    /// Convenience overload for the very common one-parameter case:
    /// `cache.refactor_parametric(branch_id, new_value)`.
    [[nodiscard]] ParametricRefactorResult refactor_parametric(
        Index branch_id, Real new_value,
        ParametricRefactorMode mode = ParametricRefactorMode::AllActive) {
        ParametricUpdate one{branch_id, new_value};
        return refactor_parametric(
            std::span<const ParametricUpdate>(&one, 1), mode);
    }

    /// Re-assemble and path-refactor every resident segment (and rank-1
    /// solver if active) after the caller updated parameters directly in
    /// `pool_` (e.g. online electrothermal feedback mutating a switch's
    /// `g_on` or a diode's `(g_on, V_f)`). Invalidates all event tables
    /// (`event_entries_`, `aux_event_entries_`, `aux_rich_entries_`) and
    /// bumps `generation_` so cached segment pointers reload cleanly.
    [[nodiscard]] ParametricRefactorResult refactor_branches(
        std::span<const Index> branch_ids,
        ParametricRefactorMode mode = ParametricRefactorMode::AllActive) {
        ParametricRefactorResult result;
        const auto t0 = std::chrono::steady_clock::now();
        if (branch_ids.empty()) {
            const auto t1 = std::chrono::steady_clock::now();
            result.wall_time_us =
                std::chrono::duration<double, std::micro>(t1 - t0).count();
            return result;
        }

        event_entries_.clear();
        aux_event_entries_.clear();
        for (auto& t : aux_rich_entries_) t.clear();
        bump_generation_();

        std::set<Index> affected_cols_set;
        for (const Index bid : branch_ids) {
            const auto cols = pool_.columns_affected_by_branch(bid, graph_);
            for (const Index c : cols) affected_cols_set.insert(c);
        }
        const std::vector<Index> affected_cols(
            affected_cols_set.begin(), affected_cols_set.end());
        const std::span<const Index> affected_cols_span{
            affected_cols.data(), affected_cols.size()};

        std::vector<topology::SwitchStateMask> masks_to_process;
        if (mode == ParametricRefactorMode::CurrentOnly) {
            if (rank1_initialized_) {
                masks_to_process.push_back(rank1_mask_);
            }
        } else {
            masks_to_process.reserve(segments_.size() +
                                     (rank1_initialized_ ? 1 : 0));
            for (const auto& [m, _seg] : segments_) {
                masks_to_process.push_back(m);
            }
            if (rank1_initialized_ &&
                std::find(masks_to_process.begin(), masks_to_process.end(),
                          rank1_mask_) == masks_to_process.end()) {
                masks_to_process.push_back(rank1_mask_);
            }
        }

        for (const auto& mask : masks_to_process) {
            ++result.masks_processed;
            if (refactor_one_parametric_(mask, affected_cols_span)) {
                ++result.path_refactor_hits;
            } else {
                ++result.fallback_hits;
            }
        }

        const auto t1 = std::chrono::steady_clock::now();
        result.wall_time_us =
            std::chrono::duration<double, std::micro>(t1 - t0).count();
        return result;
    }

private:
    /// Build a CacheError with the failure LOCALISED where possible
    /// (v2.0 Phase 1). The cache runs on the Pulsim LU backend, so
    /// `singular_index()` is a real column here; the structural
    /// probe covers the rest.
    [[nodiscard]] CacheError make_cache_error_(
        CacheError::Kind kind,
        const topology::SwitchStateMask& mask,
        Real dt,
        const sparse::Matrix& J,
        const sparse::DirectSolver* solver) const {
        CacheError e{.kind = kind, .mask = mask, .dt = dt};
        // ONE resolution feeds both fields (adversarial-review
        // finding cache-error-detail-and-failing-row-use-inverted-
        // precedence): computing them independently let the human
        // sentence and the machine-readable row name DIFFERENT
        // devices, which is the one thing a GUI highlight must never
        // do.
        const auto diag = diagnose_singular(graph_, pool_, J, solver);
        e.detail      = diag.text;
        e.failing_row = diag.row;
        return e;
    }

    /// Non-throwing build of a single segment. Returns the
    /// segment by move on success, or a `CacheError` carrying
    /// the singularity kind + mask + dt on failure.
    [[nodiscard]] std::expected<PwlSegment, CacheError>
    try_make_segment(const topology::SwitchStateMask& mask, Real dt) {
        sparse::Matrix J;
        Vector b;
        asm_.assemble(graph_, pool_, mask, dt, J, b);
        if (gauge_islands_) gauge_pin_(mask, J);

        // v1.4.0: each segment's solver is the Pulsim in-house LU
        // (`Backend::Auto` → Pulsim since v1.3.0). This gives
        // `refactor_parametric` access to `partial_refactor` on the
        // per-mask cached factor; the legacy two-arg
        // `make_default_solver(state_size, Backend::Auto)` call is
        // bit-identical to the v1.3.0 result on real-scalar SPD
        // matrices. The no-arg `make_default_solver()` overload
        // (Eigen baseline) is now kept only for the showcase /
        // sanity-check tests that pin the Eigen behaviour for
        // paper-comparison purposes.
        auto solver = sparse::make_default_solver(
            pool_.state_size(graph_), sparse::Backend::Auto);
        if (pivot_nominal_) solver->set_pivot_nominal(pivot_nominal_);
        if (!analyze_shared_(*solver, J, dt > Real{0})) {
            return std::unexpected(make_cache_error_(
                CacheError::Kind::StructurallySingular, mask, dt, J,
                solver.get()));
        }
        if (!solver->factorize(J)) {
            return std::unexpected(make_cache_error_(
                CacheError::Kind::NumericallySingular, mask, dt, J,
                solver.get()));
        }

        PwlSegment seg;
        seg.J = std::move(J);
        seg.b_constant = std::move(b);
        seg.solver = std::move(solver);
        seg.state_size = pool_.state_size(graph_);
        return seg;
    }

    /// Throwing wrapper — the existing kernel hot path. Delegates
    /// to `try_make_segment` and translates the typed error into
    /// a `runtime_error` whose `what()` matches the V0 format
    /// callers (and tests) already grep for.
    [[nodiscard]] PwlSegment make_segment(
        const topology::SwitchStateMask& mask, Real dt) {
        auto r = try_make_segment(mask, dt);
        if (!r) {
            if (r.error().kind != CacheError::Kind::MaskNotBuilt) {
                throw SingularError(r.error().what());
            }
            throw std::runtime_error(r.error().what());
        }
        return std::move(*r);
    }

    /// Non-throwing single-segment insert at the current dt.
    /// Used by `try_lookup`'s lazy-mode path.
    [[nodiscard]] std::expected<void, CacheError>
    try_build_one_segment(const topology::SwitchStateMask& mask) {
        auto seg = try_make_segment(mask, dt_);
        if (!seg) {
            return std::unexpected(seg.error());
        }
        // v2.0 Phase 1: LRU eviction BEFORE the insert (lazy mode
        // only — see the budget block above). Reference-safety
        // contract: callers must not hold segment references across
        // cache-mutating calls (a lazy insert reallocates under the
        // flat_map Dictionary config, and eviction erases under
        // either config) — every in-repo caller consumes its
        // `lookup()` reference before the next cache call
        // (run_transient's Newton path included). The incoming
        // segment is ALWAYS inserted even when it alone exceeds the
        // budget — refusing to build would turn a memory knob into
        // a wrong-answer knob.
        if (lazy_mode_ && segment_budget_bytes_ > 0) {
            const std::size_t incoming = seg->approx_bytes();
            std::size_t resident = segment_cache_bytes();
            while (!segments_.empty() &&
                   resident + incoming > segment_budget_bytes_) {
                auto victim = segments_.begin();
                for (auto it = segments_.begin();
                     it != segments_.end(); ++it) {
                    if (it->second.tick() < victim->second.tick()) {
                        victim = it;
                    }
                }
                resident -= victim->second.approx_bytes();
                segments_.erase(victim);
                segment_evictions_.fetch_add(
                    1, std::memory_order_relaxed);
            }
        }
        seg->touch(lru_clock_.fetch_add(
            std::uint64_t{1}, std::memory_order_relaxed) + 1);
        bump_generation_();   // insert (and any eviction above)
        segments_.emplace(mask, std::move(*seg));
        return {};
    }

    /// Insert a primary-cache segment at the current dt.
    /// Eager `build()` calls in a loop; lazy `lookup()` on
    /// demand.
    void build_one_segment(const topology::SwitchStateMask& mask) {
        bump_generation_();
        segments_.emplace(mask, make_segment(mask, dt_));
    }

    /// Dispatch a single parametric update to the correct pool
    /// mutator based on the stored device kind. v1.4.0 supports
    /// Resistor, Inductor, Capacitor, VoltageSource. Other kinds
    /// raise std::out_of_range — caller is expected to either avoid
    /// the update or rebuild the cache from scratch via
    /// `build_lazy(dt_)`.
    void apply_parametric_update_(const ParametricUpdate& upd) {
        const auto kind = pool_.kind_of(upd.branch_id);
        using SK = DevicePool::StoredKind;
        switch (kind) {
            case SK::Resistor:
                pool_.update_resistor_R(upd.branch_id, upd.new_value);
                break;
            case SK::Inductor:
                pool_.update_inductor_L(upd.branch_id, upd.new_value);
                break;
            case SK::Capacitor:
                pool_.update_capacitor_C(upd.branch_id, upd.new_value);
                break;
            case SK::VoltageSource:
                pool_.update_voltage_source_V(upd.branch_id,
                                                upd.new_value);
                break;
            default:
                throw std::out_of_range(std::format(
                    "PwlStateSpaceCache::refactor_parametric: "
                    "branch {} has device kind {} which is not "
                    "supported by the v1.4.0 parametric refactor "
                    "pipeline (Resistor / Inductor / Capacitor / "
                    "VoltageSource only). Rebuild the cache via "
                    "build_lazy(dt) after updating this device.",
                    upd.branch_id, static_cast<int>(kind)));
        }
    }

    /// Re-assemble + refactor one (mask, segment) for the parametric
    /// case. Updates BOTH the primary segment (if cached) AND the
    /// rank-1 sliding solver (if initialized at this mask) — the
    /// two paths share a logical mask but have independent solver
    /// instances. Returns true if every applicable target took the
    /// path-based update; false if any target fell back to fresh
    /// `factorize()`. Throws std::runtime_error on fresh-factorize
    /// numerical singularity (no recovery — the parameter values are
    /// genuinely problematic).
    [[nodiscard]] bool refactor_one_parametric_(
        const topology::SwitchStateMask& mask,
        std::span<const Index> affected_cols) {
        // We may update BOTH a primary segment AND the rank-1
        // sliding solver if the mask matches both. Re-assemble
        // (J, b) once per target so refactor_solver_'s `std::move`
        // of new_J doesn't fight between paths.
        bool any_target_existed = false;
        bool any_path_succeeded = false;

        auto it = segments_.find(mask);
        if (it != segments_.end()) {
            any_target_existed = true;
            bump_generation_();
            sparse::Matrix new_J;
            Vector new_b;
            asm_.assemble(graph_, pool_, mask, dt_, new_J, new_b);
            const bool ok = refactor_solver_(
                it->second.solver.get(),
                it->second.J, it->second.b_constant,
                new_J, new_b, affected_cols);
            any_path_succeeded = any_path_succeeded || ok;
            // Just re-stamped and re-factored: this segment is the
            // freshest thing in the cache, not the stalest. Without
            // the touch it stays first in line for eviction and a
            // path-aware sweep pays to rebuild what it just paid to
            // refactor (adversarial-review finding F6-b).
            it->second.touch(lru_clock_.fetch_add(
                std::uint64_t{1}, std::memory_order_relaxed) + 1);
        }
        if (rank1_initialized_ && mask == rank1_mask_) {
            any_target_existed = true;
            sparse::Matrix new_J;
            Vector new_b;
            asm_.assemble(graph_, pool_, mask, dt_, new_J, new_b);
            // The rank-1 sliding solver doesn't cache J (it
            // re-assembles every solve_rank1 call), but its
            // factor + b_constant are stateful and must be
            // refreshed here so any subsequent solve_rank1 sees
            // the post-update pool values.
            sparse::Matrix dummy_old_J;
            const bool ok = refactor_solver_(
                rank1_solver_.get(),
                dummy_old_J,
                rank1_b_constant_,
                new_J, new_b, affected_cols);
            any_path_succeeded = any_path_succeeded || ok;
        }
        if (!any_target_existed) {
            // No cached factor for this mask anywhere. Count as
            // fallback so the result invariant still holds; the
            // next solve(mask) will lazily build a fresh segment
            // from the post-update pool.
            return false;
        }
        return any_path_succeeded;
    }

    /// Common path-vs-factorize logic shared by primary and rank-1
    /// segments. Mutates `seg_J` + `seg_b` to the new values on
    /// return regardless of which path was taken.
    [[nodiscard]] bool refactor_solver_(
        sparse::DirectSolver* solver,
        sparse::Matrix& seg_J, Vector& seg_b,
        sparse::Matrix& new_J, Vector& new_b,
        std::span<const Index> affected_cols) {
        const Index n = static_cast<Index>(pool_.state_size(graph_));
        const bool can_try_partial =
            solver->supports_partial_refactor();

        // Decide whether to attempt the path-based update. Same
        // ratio gate as the multi-bit case: if the union path
        // covers > MAX_PATH_LENGTH_RATIO of n, the path-based
        // update wouldn't be cheaper than fresh factorize.
        bool try_path = can_try_partial && !affected_cols.empty();
        if (try_path) {
            const Index path_len =
                solver->partial_refactor_count_path(affected_cols);
            const Real ratio = n > 0
                ? (static_cast<Real>(path_len) / static_cast<Real>(n))
                : Real{1};
            try_path = (ratio <= sparse::MAX_PATH_LENGTH_RATIO);
        }

        bool refactored_via_partial = false;
        if (try_path) {
            refactored_via_partial =
                solver->partial_refactor(new_J, affected_cols);
        }

        if (!refactored_via_partial) {
            if (!solver->factorize(new_J)) {
                throw SingularError(
                    "PwlStateSpaceCache::refactor_parametric: full "
                    "factorize fallback failed (numerically singular). "
                    "Check the updated parameter values.");
            }
        }

        // Mutate the cached segment's J + b in place so subsequent
        // solve() calls return the post-update result.
        seg_J = std::move(new_J);
        seg_b = std::move(new_b);
        return refactored_via_partial;
    }

    /// Compute the DEDUPED list of MNA column indices that change
    /// between two switch masks. For each switch bit that differs, the
    /// affected columns come from
    /// `DevicePool::columns_affected_by_switch(sw_idx, graph)` (the
    /// switch's two terminal nodes, skipping ground anchors). Multiple
    /// switches sharing a node produce a single deduplicated entry.
    ///
    /// v1.4.0 (openspec/changes/add-generalised-path-refactor Part A):
    /// dedup is now done HERE rather than left to the solver, because
    /// the solver's `partial_refactor_count_path()` query needs a
    /// canonical input to give a meaningful answer to the
    /// `MAX_PATH_LENGTH_RATIO` gate. Dedup at the call site keeps the
    /// solver's API surface narrow (it just walks the set it's given).
    ///
    /// Consumed by `DirectSolver::partial_refactor` overrides that
    /// implement path-based re-elimination. Backends without
    /// `partial_refactor` support return false; `solve_rank1`'s
    /// fallback to full `factorize` engages transparently.
    [[nodiscard]] std::vector<Index> compute_changed_columns_(
        const topology::SwitchStateMask& prev_mask,
        const topology::SwitchStateMask& curr_mask) const {
        if (prev_mask.hamming_distance(curr_mask) == 0) {
            return {};
        }
        // Use a set for in-place dedup. Switches sharing a node (common
        // in half-bridge / full-bridge topologies where both legs
        // anchor to the same midpoint) would otherwise produce
        // duplicate column entries — fine for the solver's path-union
        // (its in_path bitmap dedupes anyway) but bad for the count
        // query which counts unique paths.
        std::set<Index> uniq;
        Size switch_idx = 0;
        for (Index b_id = 0; b_id < graph_.num_branches(); ++b_id) {
            const auto& branch = graph_.branch(b_id);
            if (branch.kind == topology::BranchKind::Switch) {
                if (prev_mask.get(switch_idx) != curr_mask.get(switch_idx)) {
                    if (branch.from >= 0) uniq.insert(branch.from);
                    if (branch.to   >= 0) uniq.insert(branch.to);
                    if (const Index v =
                            pool_.branch_var_id_for_switch(branch.id, graph_);
                        v >= 0) {
                        uniq.insert(v);
                    }
                }
                ++switch_idx;
            }
        }
        return std::vector<Index>(uniq.begin(), uniq.end());
    }

    const topology::Graph& graph_;
    DevicePool& pool_;
    numeric::Dictionary<topology::SwitchStateMask, PwlSegment>
        segments_;
    Real dt_ = Real{0};   // 0 = static-only build (V0)
    bool lazy_mode_ = false;
    bool gauge_islands_ = false;
    mutable std::unique_ptr<BranchStructureChecker> gauge_chk_;

    // The gauge pin: a conductance g from one island node r to ground.
    // Summed over the island's KCL rows every other stamp cancels (none
    // crosses the boundary), so g·v_r = 0: the pin carries no current, fixes
    // the island's null direction at v_r = 0 and moves no other unknown, for
    // any g > 0. g = the largest |diagonal| on the island (a scale for the
    // factor's pivoting, not a threshold); r = the node holding it.
    void gauge_pin_(const topology::SwitchStateMask& mask, sparse::Matrix& M) const {
        for (const auto& g : gauge_islands(mask)) {
            Index r = g.nodes.front();
            Real gmax = Real{0};
            for (const Index v : g.nodes) {
                const Real d = std::abs(M.coeff(v, v));
                if (d > gmax) { gmax = d; r = v; }
            }
            if (gmax == Real{0})   // an island of capacitors only: the matrix's own scale
                for (Index v = 0; v < M.rows(); ++v) gmax = std::max(gmax, std::abs(M.coeff(v, v)));
            M.coeffRef(r, r) += gmax > Real{0} ? gmax : Real{1};
        }
    }

    // -------------------------------------------------------------
    // v2.0 Phase 1 — event-dt solver entries (`solve_at`).
    //
    // One entry per recently-evented mask, LRU-bounded by the byte
    // budget. Each stores `G` and `C` scattered onto the pattern of
    // its `J`, so a dt change is an in-place `J = G + (1/dt)·C` +
    // numeric factorize on the entry's ONE symbolic analysis — replacing the v1.x
    // exact-Real-dt-keyed map that retained a full analyzed +
    // factorized segment per (mask, dt) pair forever.
    // `mutable` so `solve_at` (const) can populate on demand.
    // -------------------------------------------------------------
    struct EventEntry {
        sparse::Matrix J;          // J at current_dt (union pattern)
        std::vector<Real> gs;      // G on J's pattern (dt > 0 only)
        std::vector<Real> cs;      // 1/dt coefficients on J's pattern
        Vector b_constant;          // dt-independent source stamps
        std::unique_ptr<sparse::DirectSolver> solver;  // analyzed once
        Real current_dt = Real{-1};
        /// Atomic for the same reason PwlSegment's is: the solve_at
        /// HIT branch writes this from a const method that the
        /// Python bindings reach with the GIL released, and a hit
        /// performs NO structural mutation — so it is a plain data
        /// race, not a container-mutation hazard. (An earlier
        /// comment here argued the opposite from "solve_at always
        /// mutates"; that is true of MISSES only, i.e. exactly the
        /// path where the race is NOT.) Relaxed: the LRU needs
        /// approximate recency, nothing more.
        mutable std::atomic<std::uint64_t> lru_tick{0};
        /// Which assembly REGIME the entry's symbolic analysis was
        /// taken under. `J(dt)` for dt > 0 is the dynamic pattern
        /// (capacitor blocks, inductor rows, transformer cross
        /// terms); at dt <= 0 those stamps are absent entirely, so
        /// the two are DIFFERENT sparsity patterns. Reusing one
        /// analysis across the boundary would violate the solver
        /// contract ("factorize on a matrix with matching pattern")
        /// — it happens to work on the in-house LU, which rebuilds
        /// the pattern inside factorize, but is unsound in general
        /// and would silently corrupt `partial_refactor`. Track it
        /// and re-analyze on a regime change (Phase-1 audit F6).
        bool analyzed_dynamic = false;

        EventEntry() = default;
        EventEntry(EventEntry&& o) noexcept
            : J{std::move(o.J)}, gs{std::move(o.gs)}, cs{std::move(o.cs)},
              b_constant{std::move(o.b_constant)},
              solver{std::move(o.solver)},
              current_dt{o.current_dt},
              lru_tick{o.tick()},
              analyzed_dynamic{o.analyzed_dynamic} {}
        EventEntry& operator=(EventEntry&& o) noexcept {
            if (this != &o) {
                J                = std::move(o.J);
                gs               = std::move(o.gs);
                cs               = std::move(o.cs);
                b_constant       = std::move(o.b_constant);
                solver           = std::move(o.solver);
                current_dt       = o.current_dt;
                analyzed_dynamic = o.analyzed_dynamic;
                touch(o.tick());
            }
            return *this;
        }
        [[nodiscard]] std::uint64_t tick() const noexcept {
            return lru_tick.load(std::memory_order_relaxed);
        }
        void touch(std::uint64_t t) const noexcept {
            lru_tick.store(t, std::memory_order_relaxed);
        }
        /// Estimated resident bytes (J, the scattered split, b and the
        /// solver's factor) for the event-table budget.
        [[nodiscard]] std::size_t approx_bytes() const noexcept {
            const auto nnz  = static_cast<std::size_t>(J.nonZeros());
            const auto cols = static_cast<std::size_t>(J.cols());
            std::size_t total =
                nnz * (sizeof(Real) + sizeof(sparse::Matrix::StorageIndex)) +
                (cols + 1) * sizeof(sparse::Matrix::StorageIndex) +
                (gs.size() + cs.size()) * sizeof(Real) +
                static_cast<std::size_t>(b_constant.size()) * sizeof(Real);
            if (solver) total += solver->factor_bytes();
            return total;
        }
        EventEntry(const EventEntry&) = delete;
        EventEntry& operator=(const EventEntry&) = delete;
    };

    /// Erase the least-recently-used event entry; returns its bytes.
    /// Called only when a NEW mask arrives and the budget is full.
    std::size_t evict_lru_event_entry_() const {
        if (event_entries_.empty()) return 0;
        auto victim = event_entries_.begin();
        for (auto it = event_entries_.begin();
             it != event_entries_.end(); ++it) {
            if (it->second.tick() < victim->second.tick()) {
                victim = it;
            }
        }
        const std::size_t bytes = victim->second.approx_bytes();
        event_entries_.erase(victim);
        return bytes;
    }

    mutable numeric::Dictionary<topology::SwitchStateMask,
                                 EventEntry> event_entries_;
    // swap_aux_events: the out-of-band table and its counters
    mutable numeric::Dictionary<topology::SwitchStateMask,
                                 EventEntry> aux_event_entries_;
    mutable std::uint64_t aux_counters_[4] = {0, 0, 0, 0};
    mutable std::array<numeric::Dictionary<topology::SwitchStateMask, EventEntry>, 2>
        aux_rich_entries_;

    // Monotonic recency clock shared by the event-entry LRU and
    // the lazy segment LRU. `mutable` — bumped from const solve
    // paths; atomic so concurrent hits on a shared warm cache
    // only race benignly on recency ORDER, never on the counter
    // itself (adversarial-review finding ZA-1 hygiene).
    mutable std::atomic<std::uint64_t> lru_clock_{0};
    std::atomic<std::uint64_t> generation_{0};
    void bump_generation_() noexcept {
        generation_.fetch_add(1, std::memory_order_relaxed);
    }

    // update-linear-time-assembly tier 1: one pattern template per
    // assembly regime and one symbolic analysis per regime, shared by
    // segments, event entries and the rank-1 solver. Mutated only on the
    // miss paths, which already mutate the cache.
    mutable SegmentAssembler asm_;
    mutable std::shared_ptr<const sparse::SymbolicAnalysis> sym_dynamic_;
    mutable std::shared_ptr<const sparse::SymbolicAnalysis> sym_static_;
    mutable std::atomic<std::uint64_t> symbolic_analyses_{0};
    mutable std::atomic<std::uint64_t> symbolic_fallbacks_{0};
    std::shared_ptr<SymbolicPlan> plan_;  // add-immutable-circuit-ir

    /// Analyse `J` on `solver`, adopting the regime's shared analysis
    /// when `J` has its pattern. Returns `analyze`'s verdict.
    [[nodiscard]] bool analyze_shared_(sparse::DirectSolver& solver,
                                       const sparse::Matrix& J,
                                       bool dynamic) const {
        auto& sym = dynamic ? sym_dynamic_ : sym_static_;
        bool seeded = false;
        if (!sym && plan_) {
            sym = plan_->get(dynamic);
            seeded = sym != nullptr;
        }
        if (sym && solver.adopt_symbolic(*sym, J)) {
            return true;
        }
        if (seeded) sym.reset();  // the plan's pattern is not this one
        if (!solver.analyze(J)) {
            return false;
        }
        symbolic_analyses_.fetch_add(1, std::memory_order_relaxed);
        auto mine = solver.export_symbolic(J);
        if (!sym) {
            sym = std::move(mine);
            if (plan_ && sym) plan_->offer(dynamic, sym);
        } else if (mine) {
            // A sharing-capable backend refused the shared analysis:
            // the pattern differs from the regime's.
            symbolic_fallbacks_.fetch_add(1, std::memory_order_relaxed);
        }
        return true;
    }

    // Layer 4 V8: sliding solver + state for the rank-1 fast-path
    // (`solve_rank1`). Independent of `segments_`. `mutable` so
    // `solve_rank1` (const) can update them.
    mutable std::unique_ptr<sparse::DirectSolver> rank1_solver_;
    mutable topology::SwitchStateMask rank1_mask_{};
    mutable Vector                     rank1_b_constant_;
    mutable bool                       rank1_initialized_ = false;
    mutable sparse::Backend            rank1_backend_hint_ = sparse::Backend::Auto;
    std::shared_ptr<const sparse::PivotNominal> pivot_nominal_;   // set_pivot_nominal

    // Layer 4 V8 telemetry. Atomic so a background thread can sample
    // mid-simulation without locking; const-correct for use inside
    // const `solve_rank1` and const `metrics()`.
    mutable std::atomic<std::uint64_t> rank1_hits_{0};
    mutable std::atomic<std::uint64_t> multi_bit_rank1_hits_{0};
    mutable std::atomic<std::uint64_t> full_refactor_hits_{0};
    mutable std::atomic<std::uint64_t> fallbacks_{0};

    // v2.0 Phase 1 telemetry — same atomic-sampling contract.
    mutable std::atomic<std::uint64_t> segment_evictions_{0};
    mutable std::atomic<std::uint64_t> event_hits_{0};
    mutable std::atomic<std::uint64_t> event_refactors_{0};
    mutable std::atomic<std::uint64_t> event_builds_{0};
    mutable std::atomic<std::uint64_t> event_evictions_{0};

    // v2.0 Phase 1 — lazy segment cache byte budget (audit finding
    // `no-mode-cache-eviction`). 0 disables eviction. The default
    // is deliberately generous: far above any realistic per-mode
    // working set, so behaviour is unchanged for normal runs while
    // a mode-random-walking week-long simulation can no longer grow
    // RSS without bound. Applies to LAZY mode only — an eager
    // `build()` is an explicit request to hold all 2^N factors,
    // and evicting one would break the eager `lookup()` contract.
    std::size_t segment_budget_bytes_ = kDefaultSegmentBudgetBytes;
};

}  // namespace pulsim::pwl
