#pragma once

// =============================================================================
// Pulsim — Layer 4 V3: Nonlinear Newton on cached linear factor
// =============================================================================
//
// `pulsim-v2-nonlinear-segment-newton` Phase 1.
//
// The Newton iteration on top of the LINEAR cached matrix.
// Layer 4 V0-V2 cached J_lin and b_lin (and pre-factored).
// Nonlinear devices add g(x) that depends on x. The combined
// system is:
//
//   f(x) = J_lin · x + b_lin + g(x) = 0
//   J(x) = J_lin + ∂g/∂x
//
// Newton:
//   J(x_k) · dx = -f(x_k)
//   x_{k+1} = x_k + dx
//
// At each iteration we re-factor J_lin + J_nl(x_k). The factor
// cost is the same as v1's per-step refactor, BUT we still
// amortize the assembly: J_lin is built ONCE per switch state,
// and many simulation steps re-use that base. Only the small
// nonlinear delta changes per iteration.

#include <cstring>

#include "pulsim/numeric/dense.hpp"
#include "pulsim/numeric/types.hpp"
#include "pulsim/pwl/device_pool.hpp"
#include "pulsim/pwl/row_names.hpp"
#include "pulsim/events/step_hooks.hpp"   // PULSIM_HOOKS_NOINLINE
#include "pulsim/pwl/segment.hpp"
#include "pulsim/solver/result.hpp"
#include "pulsim/sparse/matrix.hpp"
#include "pulsim/sparse/solver.hpp"
#include "pulsim/topology/graph.hpp"

#include <algorithm>
#include <cstdint>
#include <format>
#include <memory>
#include <optional>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace pulsim::pwl {

/// Nonlinear stamping callback. Given the current Newton iterate
/// `x`, fills `J_nl` and `f_nl` with the nonlinear contributions
/// and returns the residual norm (`max(|i_nl|)` for diagnostic
/// reporting).
///
/// Implementations should:
///   1. Zero J_nl and f_nl up front.
///   2. Walk the graph for `BranchKind::Nonlinear` branches.
///   3. Stamp the standard 2-terminal pattern using Layer 2's
///      `evaluate_current_and_jacobian<T>`.
using NonlinearRefreshFn = std::function<
    Real(const Vector& x,
         sparse::Matrix& J_nl,
         Vector& f_nl,
         const topology::Graph& graph,
         const DevicePool& pool)>;

/// Per-run Newton workspace (update-newton-persistent-solver, stages A1
/// and A2).
///
/// Holds the combined Jacobian `J = J_lin + J_nl` on the union pattern
/// of the two operands, written in place through two slot arrays (the
/// per-entry sum is Eigen's: `a + b`, `a + 0`, `0 + b`), and one direct
/// solver analysed once per pattern and refactorised in place. The
/// pattern is checked after every refresh (index arrays of both
/// operands); a change rebuilds the slots and analyses again.
///
/// `backend` (stage A2): the engines' run workspaces use the in-house
/// Gilbert–Peierls LU (`Pulsim`), whose refactor allocates nothing; a
/// call without a workspace (DC paths, continuation) keeps
/// `Eigen::SparseLU`, so the DC cascade is unchanged. One workspace per
/// run: never shared between threads.
struct NewtonWorkspace {
    sparse::Backend backend = sparse::Backend::Pulsim;
    // Opt-in (the transient engines' run workspaces): after a failed line search, later
    // searches of that solve may take 32 halvings instead of 8. See the backtrack in solve_with_newton_in_place.
    bool deep_backtrack = false;
    // Opt-in (the fixed engine's run workspace, add-variable-nominal-and-units 5.2): one
    // max(1, nu_k) per unknown from declared nominals; the step test then also passes when
    // every |dx_k| < tol_dx * min(dx_scale_k, 10 * max(1, max |x_j| over the j of k's kind)).
    // Empty (nothing declared, every other caller): the absolute ||dx||_inf < tol_dx alone.
    Vector dx_scale;
    std::vector<std::uint8_t> dx_kind;   // per unknown, with dx_scale: its kind (ids < dx_kind_now.size())
    std::vector<Real> dx_kind_now;       // per kind: max |x_j| of the iterate under test
    std::vector<Real> dx_kind_peak;      // per kind: max |x_j| over the run's converged solves
    bool dx_scale_evaluated = false;     // the nominal test ran at least once
    // With dx_scale: per node row, the conductance at or below which a coupling does not hold
    // the node (1e-6 * rho_k / nu_k, tasks 4.2's rule): newton_nominal_island_dx_ok.
    Vector dx_weak_g;
    std::uint64_t island_cm_accepts = 0; // step tests passed on an island's common mode
    std::vector<Index> cm_up, cm_ref, cm_cnt;   // scratch of that test
    std::vector<Real> cm_s, cm_a, cm_g, cm_r;
    std::vector<char> cm_need;

    // Counters, monotonic over the workspace's life.
    std::uint64_t solves         = 0;   // solve_with_newton_b_extra calls
    std::uint64_t iterations     = 0;   // Newton iterations
    std::uint64_t analyses       = 0;   // symbolic analyses (plain path)
    std::uint64_t factorizations = 0;   // numeric factorisations (plain path)
    std::uint64_t factor_skips   = 0;   // factorisations skipped: same bits as the last one
    std::uint64_t partial_refactors = 0;   // only the device (trailing) columns redone
    std::uint64_t lm_attempts    = 0;   // LM factorisation attempts
    std::uint64_t lm_floor_accepts = 0; // LM solves accepted at their floor (see NewtonCounters)
    std::uint64_t lm_plain_retakes = 0; // requested-LM solves a plain retake finished
    std::vector<std::uint16_t> iterations_per_solve;   // per call

    /// Move the counters out, for `SimulationResult::newton`.
    [[nodiscard]] solver::NewtonCounters take_counters() {
        solver::NewtonCounters c;
        c.solves = solves;
        c.iterations = iterations;
        c.analyses = analyses;
        c.factorizations = factorizations;
        c.factor_skips = factor_skips;
        c.partial_refactors = partial_refactors;
        c.lm_attempts = lm_attempts;
        c.lm_floor_accepts = lm_floor_accepts;
        c.lm_plain_retakes = lm_plain_retakes;
        c.nominal_island_accepts = island_cm_accepts;
        c.iterations_per_solve = std::move(iterations_per_solve);
        return c;
    }

    sparse::Matrix J;                    // combined Jacobian
    sparse::Matrix J_nl;                 // refresh target
    // Line-search / LM refresh target. Compressed after every refresh,
    // like J_nl. On Eigen 3.4.x, inserting into an emptied compressed
    // matrix (resize / setZero) hands all its spare capacity to the first
    // column, and an out-of-order insert then reallocates to that
    // capacity plus a few entries: a persistent target that is never
    // squeezed grows on every refill and is copied whole on every
    // insert (120 s CI timeout on Ubuntu's 3.4.0; Eigen 5 is immune).
    // makeCompressed squeezes the storage back to nnz.
    sparse::Matrix J_nl_trial;
    Vector f_nl, f_nl_trial, jx, f, neg_f, dx, x_trial, f_trial;
    Vector ro_f, ro_x;   // roundoff acceptance: f(x_k), x_k of the last iteration
    Vector ro_scale;     // roundoff acceptance: row scale at the call's start state
    Vector ro_ax0, ro_tmp;   // its operands |x_0| and J_nl·|x_0|: no allocation per solve
    Real ro_x0_inf = 0;  // roundoff acceptance: |x_0|_inf of the call
    Vector ro_cand;      // roundoff acceptance: the last iterate that passed it in the loop
    std::unique_ptr<sparse::DirectSolver> solver;   // analysed for J

    /// Factorise `A` with `solver`, or keep its factor when A's values are bit for bit the
    /// last factorised ones (memcmp: -0.0 vs +0.0 refactors). The factor is a function of the
    /// values and the analysis only, so the solve is unchanged. The shockley buck's OFF diode
    /// underflows to exactly G_min and J repeats while the switch is ON.
    [[nodiscard]] bool factorize_or_reuse(const sparse::Matrix& A) {
        const auto nnz = static_cast<std::size_t>(A.nonZeros());
        if (fact_ok_ && fact_solver_ == solver.get() && fact_vals_.size() == nnz
            && std::memcmp(fact_vals_.data(), A.valuePtr(), nnz * sizeof(Real)) == 0) {
            ++factor_skips;
            return true;
        }
        // Only the device columns changed (pwl: same mask and dt): redo those columns of
        // the factor, bit for bit factorize's (speed plan item 6, B2).
        if (fact_ok_ && fact_solver_ == solver.get() && fact_vals_.size() == nnz
            && !trail_rng_.empty() && leading_same_(A) && solver->refactor_trailing(A)) {
            ++partial_refactors;
            for (const auto& [b, e] : trail_rng_) {
                std::copy(A.valuePtr() + b, A.valuePtr() + e, fact_vals_.data() + b);
            }
            return true;
        }
        ++factorizations;
        fact_ok_ = solver->factorize(A);
        fact_solver_ = solver.get();
        if (fact_ok_) fact_vals_.assign(A.valuePtr(), A.valuePtr() + nnz);
        return fact_ok_;
    }
    /// Analyse `A` (= L + N) with N's columns ordered last (B1), so `factorize_or_reuse`
    /// can redo only them while L's values hold.
    [[nodiscard]] bool analyze(const sparse::Matrix& A, const sparse::Matrix& N) {
        trail_cols_.clear();
        for (Index c = 0; c < N.outerSize(); ++c) {
            if (N.outerIndexPtr()[c + 1] > N.outerIndexPtr()[c]) trail_cols_.push_back(c);
        }
        solver->set_trailing_columns(trail_cols_);
        trail_rng_.clear();
        if (!solver->analyze(A)) return false;
        if (solver->trailing_active()) {
            for (const Index c : trail_cols_) {
                trail_rng_.push_back({A.outerIndexPtr()[c], A.outerIndexPtr()[c + 1]});
            }
        }
        return true;
    }
    /// A new solver (analysis) was made: its factor is not the remembered one.
    void forget_factor() { fact_ok_ = false; }
    std::vector<Real> ls, ns;            // operands scattered on J

    /// Write `J = L + N` (bit-equal to `L; += N` in Eigen) and return
    /// true when the analysis of the previous call still applies.
    bool combine(const sparse::Matrix& L, const sparse::Matrix& N) {
        bool same = valid_ && same_pattern_(L, l_outer_, l_inner_) &&
                    same_pattern_(N, n_outer_, n_inner_);
        if (!same) {
            record_(L, l_outer_, l_inner_);
            record_(N, n_outer_, n_inner_);
            if (N.nonZeros() > 0) {
                J = L + N;   // union pattern
            } else {
                J = L;
            }
            J.makeCompressed();
            slots_(L, l2j_);
            slots_(N, n2j_);
            valid_ = true;
        }
        const auto nnz = static_cast<std::size_t>(J.nonZeros());
        Real* jv = J.valuePtr();
        if (N.nonZeros() == 0) {
            // Today's path copies J_lin unchanged when J_nl is empty.
            std::copy_n(L.valuePtr(), nnz, jv);
            return same;
        }
        ls.assign(nnz, Real{0});
        ns.assign(nnz, Real{0});
        const Real* lv = L.valuePtr();
        for (std::size_t k = 0; k < l2j_.size(); ++k) ls[l2j_[k]] = lv[k];
        const Real* nv = N.valuePtr();
        for (std::size_t k = 0; k < n2j_.size(); ++k) ns[n2j_[k]] = nv[k];
        for (std::size_t k = 0; k < nnz; ++k) jv[k] = ls[k] + ns[k];
        return same;
    }

private:
    bool valid_ = false;
    bool fact_ok_ = false;
    const sparse::DirectSolver* fact_solver_ = nullptr;
    std::vector<Real> fact_vals_;
    std::vector<Index> trail_cols_;                    // N's columns, ordered last
    std::vector<std::pair<Index, Index>> trail_rng_;   // their value ranges in J
    // Every value outside the trailing columns equals the last factorised one.
    bool leading_same_(const sparse::Matrix& A) const {
        const Real* a = A.valuePtr();
        Index p = 0;
        for (const auto& [b, e] : trail_rng_) {
            if (std::memcmp(fact_vals_.data() + p, a + p, static_cast<std::size_t>(b - p) * sizeof(Real)) != 0)
                return false;
            p = e;
        }
        const auto nnz = static_cast<Index>(fact_vals_.size());
        return std::memcmp(fact_vals_.data() + p, a + p, static_cast<std::size_t>(nnz - p) * sizeof(Real)) == 0;
    }
    std::vector<Index> l_outer_, l_inner_, n_outer_, n_inner_, l2j_, n2j_;

    static bool same_pattern_(const sparse::Matrix& A,
                              const std::vector<Index>& outer,
                              const std::vector<Index>& inner) {
        const auto no = static_cast<std::size_t>(A.outerSize() + 1);
        const auto nnz = static_cast<std::size_t>(A.nonZeros());
        return outer.size() == no && inner.size() == nnz &&
               std::equal(outer.begin(), outer.end(), A.outerIndexPtr()) &&
               std::equal(inner.begin(), inner.end(), A.innerIndexPtr());
    }
    static void record_(const sparse::Matrix& A, std::vector<Index>& outer,
                        std::vector<Index>& inner) {
        outer.assign(A.outerIndexPtr(), A.outerIndexPtr() + A.outerSize() + 1);
        inner.assign(A.innerIndexPtr(), A.innerIndexPtr() + A.nonZeros());
    }
    void slots_(const sparse::Matrix& A, std::vector<Index>& out) const {
        out.resize(static_cast<std::size_t>(A.nonZeros()));
        const Index* ap = A.outerIndexPtr();
        const Index* ai = A.innerIndexPtr();
        const Index* up = J.outerIndexPtr();
        const Index* ui = J.innerIndexPtr();
        for (Index j = 0; j < A.outerSize(); ++j) {
            Index q = up[j];
            for (Index p = ap[j]; p < ap[j + 1]; ++p) {
                while (ui[q] != ai[p]) ++q;
                out[static_cast<std::size_t>(p)] = q;
            }
        }
    }
};

/// Transient-only acceptance of an iterate whose residual is at the
/// roundoff of its own row (add-newton-roundoff-acceptance). Checked
/// only where the solve would throw for an exhausted budget; DC
/// callers pass nothing and compile to the old loop. The fields after
/// `dx_rel_max` report the last call.
/// The fixed engine's last retry of a solve that would abort the run
/// (newton_direct_form_retry): the direct form again, with `G` added on the
/// diagonal of each node in `nodes` (pwl::sole_auto_tie_nodes: the preflight
/// tie that is its isolated island's only path to ground, which carries no
/// current in exact arithmetic). Accepted when the tied step passes the dx
/// test and the ORIGINAL residual passes the residual test; `pending` /
/// `pending_res` count the accepts (probe solves of the walk included) and
/// the largest original residual of the ladder walk in flight.
struct NewtonTieRetry {
    std::vector<Index> nodes;
    Real G = Real{1e-3};
    Size pending = 0;
    Real pending_res = 0;
};

struct NewtonRoundoffAcceptance {
    bool enabled = false;
    Real omega_max = Real{8} * std::numeric_limits<Real>::epsilon();
    Real dx_rel_max = Real{1e-6};
    /// Run budget: the longest run of accepted solves with no converged
    /// solve between them. Accepts are for isolated solves; a run of
    /// them is a state the solver is not tracking (BUDGET in DECISIONS).
    /// With cap_by_row_rounding an accept at its own propagated rounding
    /// is not counted (design.md D6).
    Size max_consecutive = Size{130};
    /// Also judge a floating-point fixed point at its own magnitudes
    /// (DECISIONS 12). Off: the 2.1.0 test (start-state scale only), which
    /// the fixed-step engine keeps; the variable-step engine turns it on.
    bool judge_own_scale = false;
    /// Also pass the dx cap per entry at its rows' propagated rounding
    /// (see the cap below). The variable-step engine only; the fixed
    /// engine's right-limit rule keeps its own test.
    bool cap_by_row_rounding = false;
    /// Retry a solve the delta form cannot finish in the direct form
    /// (newton_direct_form_retry). Off by default: the fixed engine turns
    /// it on only for a second walk of its dt-halving ladder, after the
    /// first walk failed and the run would abort, so a run that completed
    /// before is bit-identical.
    bool direct_form = false;
    /// With `direct_form`: a solve the direct form cannot finish either is
    /// retried with the isolated islands' ties stiffened (NewtonTieRetry).
    /// Null except on the fixed engine's third ladder walk.
    NewtonTieRetry* tie = nullptr;
    bool accepted = false;
    /// The accepted iterate passed only at its own magnitudes (the
    /// floating-point fixed point of DECISIONS 12), not at the start's.
    bool fixed_point = false;
    Real omega = 0;
    Index row = kInvalidIndex;
    /// Run counters (the caller keeps one object per run).
    Size consecutive = 0;
    Size longest = 0;
    Size total = 0;
};

/// Thrown when the run's roundoff-acceptance budget is exhausted. A
/// named error, not a Newton failure: no caller may retry it at a smaller
/// step (a retry is how the fixed engine's ladder would swallow it).
struct NewtonRoundoffBudgetExceeded : std::runtime_error {
    using std::runtime_error::runtime_error;
};

/// A plain-Newton failure as data (refactor-unified-transient-stepper 6.3,
/// DECISIONS 41): what the thrown message names, with no string built.
/// A caller that passes one to the solver gets the failure here instead
/// of a throw; `message()` formats the text the throw carries, byte for
/// byte, only when a run really ends in it. The LM and structural-
/// singularity failures still throw (their solves allocate anyway).
struct NewtonFailure {
    enum class Kind : std::uint8_t { None, NonFiniteState, NonFiniteResidual, NotConverged };
    Kind kind = Kind::None;
    Size iter = 0;                   // the iteration, or the budget (NotConverged)
    Index row_dx = kInvalidIndex;    // worst ||dx|| row
    Index row_res = kInvalidIndex;   // worst residual row (the bad one: NonFiniteResidual)
    Real dx = 0, res = 0, x_scale = 0, rhs_scale = 0, tol_dx = 0, tol_res = 0;
    // the round-off acceptance's decline note (ro_note): 0 none, 1 short, 2 windows
    int ro = 0;
    Index ro_row = kInvalidIndex;
    Real ro_omega = 0, ro_omega_max = 0, ro_b_new = 0, ro_m_new = 0, ro_b_old = 0, ro_m_old = 0;
    bool ro_dx_capped = false, ro_stagnated = false, ro_growing = false;
    int ro_n = 0, ro_kmin = 0, ro_kw = 0;

    explicit operator bool() const { return kind != Kind::None; }

    [[nodiscard]] std::string message(const topology::Graph& graph,
                                      const DevicePool& pool) const {
        constexpr Real eps = std::numeric_limits<Real>::epsilon();
        switch (kind) {
        case Kind::None: return {};
        case Kind::NonFiniteState:
            return std::format(
                "solve_with_newton: non-finite state vector at iter {} — a "
                "NaN/Inf propagated into the solution (check device "
                "parameters and matrix conditioning)",
                iter);
        case Kind::NonFiniteResidual:
            return std::format(
                "solve_with_newton: non-finite residual at iter {}, "
                "first at {} — the nonlinear refresh or b_extra "
                "produced a NaN/Inf (check device parameters and "
                "matrix conditioning)",
                iter, row_equation_label(graph, pool, row_res));
        case Kind::NotConverged: break;
        }
        std::string ro_note;
        if (ro == 1) {
            ro_note = std::format(
                " Roundoff acceptance declined: row backward error {:.2g} eps "
                "at {} (limit {:.2g} eps), ||dx|| {} 1e-6·|x_0|, {} "
                "iterations: too few for two windows.",
                ro_omega / eps, row_equation_label(graph, pool, ro_row),
                ro_omega_max / eps, ro_dx_capped ? "within" : "above", ro_n);
        } else if (ro == 2) {
            ro_note = std::format(
                " Roundoff acceptance declined: row backward error {:.2g} eps "
                "at {} (limit {:.2g} eps), ||dx|| {} 1e-6·|x_0|, {} over "
                "windows of {} to {} iterations (last {}: ||dx|| min {:.3e} "
                "max {:.3e}; the {} before: min {:.3e} max {:.3e}).",
                ro_omega / eps, row_equation_label(graph, pool, ro_row),
                ro_omega_max / eps, ro_dx_capped ? "within" : "above",
                ro_stagnated ? "stagnated"
                             : (ro_growing ? "growing" : "still contracting"),
                ro_kmin, ro_kw, ro_kw, ro_b_new, ro_m_new, ro_kw, ro_b_old,
                ro_m_old);
        }
        return std::format(
            "solve_with_newton: failed to converge after {} iterations "
            "(||dx||_inf = {:.3e} worst at {}, ||residual||_inf = {:.3e} "
            "worst at {}). Relative to this circuit's own scale that is "
            "dx/|x| = {:.2e} (|x| up to {:.3g}) and res/|b| = {:.2e} "
            "(|b| up to {:.3g}), against absolute tolerances of {:.1e} and "
            "{:.1e}. Do not loosen tol_newton_dx / tol_newton_res to get "
            "past this, even if the relative figures look converged: the "
            "absolute step test is what keeps Newton off a spurious root, "
            "and loosening it has produced silently wrong operating points "
            "(a flyback that aborted this way, re-run with loosened "
            "tolerances, reported 3.5 V instead of 15.3 V). Instead, look "
            "at the device named above, and cross-check on the other "
            "transient engine (engine='pwl' with an explicit dt, if this "
            "came from TR-BDF2 or 'auto').{}",
            iter,
            dx, row_label(graph, pool, row_dx),
            res,
            row_equation_label(graph, pool, row_res),
            dx / x_scale, x_scale,
            res / rhs_scale, rhs_scale,
            tol_dx, tol_res, ro_note);
    }
};

/// Newton's DIRECT form, x_{k+1} = J(x_k)^-1 (J_nl x_k - f_nl(x_k) - b),
/// for a transient solve whose delta-form iteration has failed. Returns
/// true with `x` converged under the delta form's own tests (absolute dx,
/// absolute or scale-relative residual); otherwise restores `x`.
///
/// Why: a nearly floating subnet (a transformer secondary held only by
/// the preflight's 1 GOhm tie and 1e-9 S off-diodes) makes J nearly
/// singular in its common mode. The delta form solves J dx = -f with f at
/// its round-off floor (1e-11 A on the PSFB of
/// test_newton_stall_and_mask_chatter.py at a 1.6e-10 s step) and 1/G
/// turns that into a 0.01-8 V random walk of the subnet's potential every
/// iteration, so the absolute dx test can never pass. The direct form
/// re-solves x itself from a right-hand side with no cancelling J_lin x
/// term: it reached a bit-for-bit fixed point (dx = 0) in two iterations
/// there. The acceptance tests are the delta form's, unchanged; DC
/// callers (no round-off object) never get here, so the cascade still
/// relies on the absolute dx test failing. Only where the caller asks
/// (NewtonRoundoffAcceptance::direct_form).
///
/// `tie` (the fixed engine's third ladder walk only): a solve the direct
/// form cannot finish either is iterated once more with `tie->G` added on
/// each tie node's diagonal. On the PSFB with a hysteretic primary the
/// plain direct form flips between two iterates; tied, it reaches a fixed
/// point whose ORIGINAL residual is -G·v(tie) on the tie row (up to 5e-7 A
/// there: the computed island potential is mV, not the exact 0), which only
/// the scale-relative test passes. The dx test is the TIED map's (the
/// original equations' step does not converge there; the tie sets the
/// island's potential); the ORIGINAL residual test is checked at both of
/// the last two iterates.
inline bool newton_direct_form_iterate(
    const PwlSegment& seg,
    const NonlinearRefreshFn& refresh,
    const topology::Graph& graph,
    const DevicePool& pool,
    Vector& x,
    const Vector& b_extra,
    Size max_iters,
    Real tol_dx,
    Real tol_res,
    NewtonWorkspace& w,
    const NewtonTieRetry* tie,
    Real* res_out) {
    const Size n = seg.state_size;
    std::optional<sparse::Matrix> L_compressed;
    const sparse::Matrix* L = &seg.J;
    if (!seg.J.isCompressed()) {
        L_compressed.emplace(seg.J);
        L_compressed->makeCompressed();
        L = &*L_compressed;
    }
    const Vector x_in = x;
    const Real b_scale = std::max({
        Real{1},
        seg.b_constant.size() == 0 ? Real{0} : seg.b_constant.cwiseAbs().maxCoeff(),
        b_extra.size() == 0 ? Real{0} : b_extra.cwiseAbs().maxCoeff()});
    sparse::Matrix& J_nl = w.J_nl;
    Vector& f_nl = w.f_nl;
    Vector& rhs = w.neg_f;
    Vector& xn = w.x_trial;
    for (Size k = 0; k < max_iters; ++k) {
        ++w.iterations;
        (void)refresh(x, J_nl, f_nl, graph, pool);
        sparse::compress_in_place(J_nl);
        if (!w.combine(*L, J_nl) || !w.solver) {
            w.solver = sparse::make_default_solver(n, w.backend);
            w.forget_factor();
            ++w.analyses;
            if (!w.analyze(w.J, J_nl)) break;
        }
        // the tie node's diagonal is in J's pattern: the tie resistor stamps it
        if (tie != nullptr) {
            for (const Index t : tie->nodes) w.J.coeffRef(t, t) += tie->G;
        }
        if (!w.factorize_or_reuse(w.J)) break;
        w.f = seg.J * x + seg.b_constant + b_extra + f_nl;   // the residual at x_k
        rhs = J_nl * x - f_nl - seg.b_constant - b_extra;
        xn.setZero(static_cast<Index>(n));
        w.solver->solve(rhs, xn);
        if (!w.f.allFinite() || !xn.allFinite()) break;
        const Real res = w.f.size() == 0 ? Real{0} : w.f.lpNorm<Eigen::Infinity>();
        const Real dx = xn.size() == 0 ? Real{0} : (xn - x).cwiseAbs().maxCoeff();
        x = xn;
        if (dx < tol_dx) {
            const Real scale = std::max(
                b_scale, x.size() == 0 ? Real{0} : x.cwiseAbs().maxCoeff());
            if (!(res < tol_res || res < tol_res * scale)) continue;
            if (tie == nullptr) return true;
            // tied: the original residual at the iterate kept, too
            (void)refresh(x, J_nl, f_nl, graph, pool);
            w.f = seg.J * x + seg.b_constant + b_extra + f_nl;
            const Real res_x = w.f.size() == 0 ? Real{0} : w.f.lpNorm<Eigen::Infinity>();
            if (w.f.allFinite() && (res_x < tol_res || res_x < tol_res * scale)) {
                *res_out = std::max(res, res_x);
                return true;
            }
        }
    }
    x = x_in;
    return false;
}

/// The declared-nominal step test where the per-unknown one fails on node voltages only
/// (add-variable-nominal-and-units 5.2 / 4.2). Nodes joined by couplings above the weak
/// conductance 1e-6 * rho / nu and held to everything else only at or below it form an
/// island (one node alone too: its row is the island's sum). Its rows sum terms R (10 S x 24 V on each side of a 0.1 Ohm resistor) that cancel
/// to the hold's current, so its common mode is fixed to eps * R / G at best (G its hold: 3e-9 S
/// of OFF devices gives ~7e-5 V) and Newton's step along it is that round-off at every
/// iteration: 3.4 % of a DCM boost stage's solves spent the 50-iteration budget there. An
/// island's common step c passes when the whole step changes the island's summed KCL by at
/// most kOmega * eps * R (that sum, the one equation that fixes c, cannot tell the two
/// iterates apart; a neighbouring island's c enters it through the weak couplings) and
/// |c| <= 1e-4 of its kind's magnitude; every node of the island then takes the per-unknown
/// test on its step less c. Islands are read from the iteration's own Jacobian (w.J), so a
/// conducting device, a capacitor to ground or a source holds its nodes and the plain test
/// stands.
PULSIM_HOOKS_NOINLINE inline bool newton_nominal_island_dx_ok(
    NewtonWorkspace& w, const Vector& x, const Vector& dx, Real alpha, Real tol_dx, Index nn) {
    // a sum of the island's rows rounds within eps * R; measured on that stage: |c| up to
    // 3.5 eps R / G over 20 ms (2.5e-4 V)
    constexpr Real kOmega = Real{16};
    constexpr Real kEps = std::numeric_limits<Real>::epsilon();
    const sparse::Matrix& J = w.J;
    const Index n = dx.size();
    if (nn < 2 || nn > n || J.rows() != n || J.cols() != n || w.dx_weak_g.size() != n) return false;
    const auto un = static_cast<std::size_t>(nn);
    const auto at = [](Index i) { return static_cast<std::size_t>(i); };
    auto& up = w.cm_up;   // union-find over the nodes; nn = ground
    up.resize(un + 1);
    for (Index i = 0; i <= nn; ++i) up[at(i)] = i;
    const auto root = [&](Index i) {
        while (up[at(i)] != i) i = up[at(i)] = up[at(up[at(i)])];
        return i;
    };
    const auto join = [&](Index a, Index b) { up[at(root(a))] = root(b); };
    auto& s = w.cm_s;         // per row: the sum of its node-column entries (a uniform shift's effect)
    auto& sa = w.cm_a;        // per row: the sum of their magnitudes
    auto& first = w.cm_ref;   // per branch row: the first node column it reads
    auto& own = w.cm_r;       // per branch row: |its own current's coefficient|
    s.assign(at(n), Real{0});
    sa.assign(at(n), Real{0});
    first.assign(at(n), Index{-1});
    own.assign(at(n), Real{0});
    for (Index c = nn; c < n; ++c) {
        for (sparse::Matrix::InnerIterator it(J, c); it; ++it) {
            if (it.row() == c) own[at(c)] = std::abs(it.value());
        }
    }
    for (Index c = 0; c < nn; ++c) {
        for (sparse::Matrix::InnerIterator it(J, c); it; ++it) {
            const Index r = it.row();
            const Real v = it.value();
            if (v == Real{0}) continue;
            if (r >= nn) {
                // A branch equation ties the nodes it reads: rigidly (a source: no own current
                // in it), or through the conductance |v| / own. An inductor's is h / 2L: on a
                // 1e-10 s sub-step it is 1e-8 S and the inductor is a current source between
                // two islands, whose levels differ by (2L / h) x the current's round-off.
                if (own[at(r)] != Real{0} && !(std::abs(v) > w.dx_weak_g[c] * own[at(r)])) continue;
                s[at(r)] += v;
                sa[at(r)] += std::abs(v);
                if (first[at(r)] < 0) first[at(r)] = c;
                else join(first[at(r)], c);
            } else {
                s[at(r)] += v;
                if (r != c && std::abs(v) > w.dx_weak_g[r]) join(r, c);
            }
        }
    }
    for (Index r = 0; r < n; ++r) {   // a row that a uniform shift changes holds its nodes
        if (r < nn) {
            if (std::abs(s[at(r)]) > w.dx_weak_g[r]) join(r, nn);
        } else if (first[at(r)] >= 0 && std::abs(s[at(r)]) > Real{1e-9} * sa[at(r)]) {
            join(first[at(r)], nn);
        }
    }
    auto& cnt = w.cm_cnt;
    auto& ref = w.cm_ref;   // (`first` is done: the same scratch)
    auto& need = w.cm_need;
    cnt.assign(un + 1, Index{0});
    ref.assign(un + 1, Index{-1});
    need.assign(un + 1, char{0});
    const Index gr = root(nn);
    for (Index k = 0; k < nn; ++k) {
        const Index r = root(k);
        if (r != gr && cnt[at(r)]++ == 0) ref[at(r)] = k;
    }
    const auto lim = [&](Index k) {
        return tol_dx * std::min(w.dx_scale[k], Real{10} * std::max(Real{1},
            w.dx_kind_now[w.dx_kind[at(k)]]));
    };
    bool any = false;
    for (Index k = 0; k < n; ++k) {
        if (std::abs(alpha * dx[k]) < lim(k)) continue;
        if (k >= nn) return false;
        const Index r = root(k);
        if (r == gr) return false;
        need[at(r)] = 1;
        any = true;
    }
    if (!any) return true;
    auto& dF = w.cm_g;   // per island: the change of its summed KCL under the step
    auto& R = w.cm_r;    // per island: the magnitudes its rows sum
    dF.assign(un + 1, Real{0});
    R.assign(un + 1, Real{0});
    for (Index c = 0; c < n; ++c) {
        const Real xc = std::abs(x[c]), dc = alpha * dx[c];
        for (sparse::Matrix::InnerIterator it(J, c); it; ++it) {
            if (it.row() >= nn) continue;
            const Index rr = root(it.row());
            if (!need[at(rr)]) continue;
            R[at(rr)] += std::abs(it.value()) * xc;
            dF[at(rr)] += it.value() * dc;
        }
    }
    for (Index k = 0; k < nn; ++k) {
        const Index r = root(k);
        if (!need[at(r)]) continue;
        const Real c = alpha * dx[ref[at(r)]];
        if (!(std::abs(alpha * dx[k] - c) < lim(k))) return false;   // the step inside the island
        if (k != ref[at(r)]) continue;
        if (!(std::abs(c) <= Real{1e-4} * std::max(Real{1}, w.dx_kind_now[w.dx_kind[at(k)]]))
            || !(std::abs(dF[at(r)]) <= kOmega * kEps * R[at(r)])) return false;
    }
    ++w.island_cm_accepts;
    return true;
}

/// The declared-nominal step test (NewtonWorkspace::dx_scale): every unknown within
/// tol_dx * max(1, nu_k), nu_k capped at 10x the largest magnitude of the iterate's unknowns
/// of the same kind (voltages by voltages, currents by currents), so a nominal declared far
/// too large loosens the test to 1e-8 of its kind's own scale at most; node voltages that
/// fail it may pass as a weak island's common mode (newton_nominal_island_dx_ok, `nn` nodes).
/// Out of line and called only when dx_scale is set: the undeclared path runs none of it.
PULSIM_HOOKS_NOINLINE inline bool newton_nominal_dx_ok(
    NewtonWorkspace& w, const Vector& x, const Vector& dx, Real alpha, Real tol_dx, Index nn) {
    const Index n = dx.size();
    if (w.dx_scale.size() != n || n == 0 || x.size() != n
        || w.dx_kind.size() != static_cast<std::size_t>(n)) return false;
    std::ranges::fill(w.dx_kind_now, Real{0});
    for (Index k = 0; k < n; ++k) {
        auto& m = w.dx_kind_now[w.dx_kind[static_cast<std::size_t>(k)]];
        m = std::max(m, std::abs(x[k]));
    }
    w.dx_scale_evaluated = true;
    bool node_fails = false;
    for (Index k = 0; k < n; ++k) {
        const Real cap = Real{10} * std::max(Real{1}, w.dx_kind_now[w.dx_kind[static_cast<std::size_t>(k)]]);
        if (std::abs(alpha * dx[k]) < tol_dx * std::min(w.dx_scale[k], cap)) continue;
        if (k >= nn) return false;
        node_fails = true;
    }
    return !node_fails || newton_nominal_island_dx_ok(w, x, dx, alpha, tol_dx, nn);
}

/// With declared nominals: the largest |x_k| per kind over the run's converged solves
/// (NewtonWorkspace::dx_kind_peak, what the cap warning compares a nominal with; a wild
/// intermediate iterate does not count).
PULSIM_HOOKS_NOINLINE inline void newton_nominal_record_peak(NewtonWorkspace& w, const Vector& x) {
    if (w.dx_kind.size() != static_cast<std::size_t>(x.size())) return;
    for (Index k = 0; k < x.size(); ++k) {
        auto& m = w.dx_kind_peak[w.dx_kind[static_cast<std::size_t>(k)]];
        m = std::max(m, std::abs(x[k]));
    }
}

/// newton_direct_form_iterate, out of line; with `tie`, a second try tied
/// (counted in `tie->pending`) when the untied one fails.
PULSIM_HOOKS_NOINLINE inline bool newton_direct_form_retry(
    const PwlSegment& seg,
    const NonlinearRefreshFn& refresh,
    const topology::Graph& graph,
    const DevicePool& pool,
    Vector& x,
    const Vector& b_extra,
    Size max_iters,
    Real tol_dx,
    Real tol_res,
    NewtonWorkspace& w,
    NewtonTieRetry* tie = nullptr) {
    if (newton_direct_form_iterate(seg, refresh, graph, pool, x, b_extra, max_iters,
                                   tol_dx, tol_res, w, nullptr, nullptr)) {
        return true;
    }
    if (tie == nullptr || tie->nodes.empty()) return false;
    Real res = 0;
    if (!newton_direct_form_iterate(seg, refresh, graph, pool, x, b_extra, max_iters,
                                    tol_dx, tol_res, w, tie, &res)) {
        return false;
    }
    ++tie->pending;
    tie->pending_res = std::max(tie->pending_res, res);
    return true;
}

/// Newton-iterated solve on top of a cached PwlSegment, with an
/// explicit `b_extra` vector. This overload composes with the
/// trap-companion history contributions from Layer 4 V1: at
/// step n+1 the caller passes `b_extra = history_compute(...)`,
/// and the residual is `J_lin·x + (b_constant + b_extra) + g(x)`.
///
/// For linear-only circuits (`refresh` returns 0 and stamps
/// nothing), the loop exits after 1 iteration with a result
/// identical to `cache.solve(mask, b_extra, x)`.
///
/// Throws `std::runtime_error` on non-convergence; with `fail` given, a
/// non-convergence or a non-finite iterate is written there instead (no
/// throw, no string) and `*fail` is reset on every other exit.
///
/// In-place form (task 2.4): `x` is the initial iterate on entry and the
/// solution on return; on a throw (or a `fail` report) it holds the last
/// iterate.
inline void solve_with_newton_in_place(
    const PwlSegment& seg,
    const NonlinearRefreshFn& refresh,
    const topology::Graph& graph,
    const DevicePool& pool,
    Vector& x,
    const Vector& b_extra,
    Size max_iters = Size{50},
    Real tol_dx  = Real{1e-9},
    Real tol_res = Real{1e-9},
    bool enable_line_search = false,
    bool enable_lm = false,
    NewtonWorkspace* ws = nullptr,
    NewtonRoundoffAcceptance* roundoff = nullptr,
    NewtonFailure* fail = nullptr) {
    const Size n = seg.state_size;
    if (fail != nullptr) fail->kind = NewtonFailure::Kind::None;
    // Hands a failure to the caller's `fail`, or throws its message.
    const auto report = [&](const NewtonFailure& f) {
        if (fail == nullptr) throw std::runtime_error(f.message(graph, pool));
        *fail = f;
    };
    const bool ro_on = roundoff != nullptr && roundoff->enabled;
    // LM asked for by the caller (enable_newton_lm), not promoted below
    const bool lm_requested = enable_lm;
    const bool line_search_in = enable_line_search;
    if (roundoff != nullptr) {
        roundoff->accepted = false;
        roundoff->fixed_point = false;
    }
    // Roundoff acceptance state: whether f(x_k), x_k were recorded this
    // call (in the workspace: no allocation per call) and the last
    // 2·kRoWindow ||dx||.
    bool ro_set = false;
    bool ro_scaled = false;
    // ||dx|| of the last 2·kRoWindow iterations and how many were recorded.
    constexpr int kRoWindow = 16;
    constexpr int kRoMinSplit = 8;   // shortest window compared (DECISIONS 11)
    // A ring (newest at ro_n - 1): one store per iteration, no shift and no
    // fill per call; unrolled into newest-first order only when the budget
    // is exhausted (the fixed engine paid 1.9 % per step for the shift).
    Real ro_ring[2 * kRoWindow];
    int ro_n = 0;
    // The variable-step engine's candidate (cap_by_row_rounding): the last
    // iterate x_k that passed the acceptance test below (stagnated windows, the
    // plain dx cap, the start-scale backward error) inside the loop. A round-off
    // cycle with a rare excursion (ll13: ||dx|| 4e-9..1.6e-8 V for 45 iterations,
    // then 1.35e-6 V in the last two; a clamped flyback: 1.004e-6 A with
    // 2.95e-5 A at iterations 17 and 48) is read as growing by the windows taken
    // at the budget's end, and the solve was declined at h_min. The candidate's
    // backward error bounds it as the final iterate's would: a later excursion
    // does not make it less of an exact solution of a nearby problem.
    // What is committed: x_k itself (w.ro_x at that iteration), the point
    // whose residual f(x_k) the test read, never x_k + dx_k; the final test
    // commits the same kind of point (the last x_k). The caller stamps the
    // device history from the returned x alone, so the iterates after x_k
    // leave nothing behind. Taken only when the final test declines: a
    // solve that converges or passes at its end is unchanged.
    // Engines: the variable-step engine only (cap_by_row_rounding), where a
    // declined solve at h_min aborts the run. The fixed engine keeps 2.1.0's
    // test bit for bit (DECISIONS 12): a declined solve there walks its
    // dt-halving ladder instead.
    bool ro_have_cand = false;
    Real ro_cand_omega = 0;
    Index ro_cand_row = kInvalidIndex;
    // ||dx|| of the last 2·kw iterations stagnated (the windows of the final test)
    const auto ro_stagnated_now = [&]() {
        const int kw = std::min(kRoWindow, ro_n / 2);
        auto dx_at = [&](int k) { return ro_ring[(ro_n - 1 - k) & (2 * kRoWindow - 1)]; };
        for (int kk = kw; kk >= std::max(2, std::min(kRoMinSplit, kw)); --kk) {
            Real bn = std::numeric_limits<Real>::infinity(), bo = bn, mn = 0, mo = 0;
            for (int k = 0; k < kk; ++k) {
                bn = std::min(bn, dx_at(k));
                mn = std::max(mn, dx_at(k));
                bo = std::min(bo, dx_at(kk + k));
                mo = std::max(mo, dx_at(kk + k));
            }
            if (bn >= Real{0.25} * bo && mn <= Real{2} * mo) return true;
        }
        return false;
    };
    if (static_cast<Size>(x.size()) != n) {
        x = Vector::Zero(static_cast<Index>(n));
    }

    // A call without a run workspace gets a call-local one: the same
    // code path, with the analysis reused across this call's iterations,
    // on Eigen's LU (the DC paths keep their factorisation).
    // Built only when needed: an Eigen sparse matrix allocates on
    // default construction.
    std::optional<NewtonWorkspace> local_ws;
    if (ws == nullptr) {
        local_ws.emplace();
        local_ws->backend = sparse::Backend::Eigen;
    }
    NewtonWorkspace& w = ws != nullptr ? *ws : *local_ws;
    ++w.solves;
    // Requested LM's floor (no damped step improves a residual under tol_res, or the plain
    // finishing steps stalled) is not a root test: on ll08 one row read 22.8 V off a 24 V
    // range and on ll12 500 rows were more than 1 % off. The solve is retaken as a plain one
    // (what the run without LM does) from the state it started at; only a retake that fails
    // keeps the floor's iterate, counted in lm_floor_accepts (review 2026-12-11p M5).
    Vector x_in;
    if (lm_requested) x_in = x;
    const auto floor_accept = [&](bool count = true) {
        if (roundoff != nullptr) roundoff->consecutive = 0;
        if (lm_requested) {
            Vector x_lm = x;
            x = x_in;
            NewtonFailure f2;
            bool ok = false;
            try {
                solve_with_newton_in_place(seg, refresh, graph, pool, x, b_extra, max_iters, tol_dx,
                                           tol_res, line_search_in, false, &w, roundoff, &f2);
                ok = f2.kind == NewtonFailure::Kind::None;
            } catch (const std::exception&) {
                ok = false;
            }
            if (ok) return;
            x = std::move(x_lm);
            if (!count) return;
            if (roundoff != nullptr) {
                roundoff->accepted = false;
                roundoff->consecutive = 0;
            }
        }
        ++w.lm_floor_accepts;
    };
    // A transient solve whose delta form exhausts its budget gets the direct
    // form (newton_direct_form_retry) before it fails; a pass is a converged solve.
    const auto direct_retry = [&]() -> bool {
        if (!ro_on || !roundoff->direct_form || !newton_direct_form_retry(seg, refresh, graph, pool, x, b_extra,
                                                max_iters, tol_dx, tol_res, w, roundoff->tie))
            return false;
        roundoff->consecutive = 0;
        return true;
    };
    // Records this call's iteration count on every exit, throws included.
    struct TraceGuard {
        NewtonWorkspace& w;
        std::uint64_t start;
        ~TraceGuard() {
            const auto k = std::min<std::uint64_t>(w.iterations - start, 65535);
            w.iterations_per_solve.push_back(static_cast<std::uint16_t>(k));
        }
    } trace_guard{w, w.iterations};
    sparse::Matrix& J_nl = w.J_nl;
    // J_nl keeps its pattern between calls of one run (task 2.3): the
    // refreshers zero its values and stamp into existing entries.
    if (J_nl.rows() != static_cast<Index>(n) || J_nl.cols() != static_cast<Index>(n)) {
        J_nl.resize(static_cast<Index>(n), static_cast<Index>(n));
    }
    sparse::zero_keep_pattern(J_nl);
    Vector& f_nl = w.f_nl;
    f_nl.setZero(static_cast<Index>(n));
    Vector& dx = w.dx;

    // Levenberg-Marquardt damping state.
    Real lm_lambda = Real{1e-6};
    constexpr Real lm_min    = Real{1e-12};
    constexpr Real lm_max    = Real{1e8};
    constexpr Real lm_shrink = Real{0.5};
    constexpr Real lm_grow   = Real{10};
    constexpr Size lm_max_attempts = Size{30};

    Real last_dx_norm  = std::numeric_limits<Real>::infinity();
    bool last_step_plain = false;   // the last dx came from w.solver's factor of J(x_k)
    Real last_res_norm = std::numeric_limits<Real>::infinity();
    // Argmax companions to the two norms above (v2.0 Phase 1) —
    // the MNA row where each is worst, for the failure message.
    Index worst_dx_row  = kInvalidIndex;
    Index worst_res_row = kInvalidIndex;

    // ----- Auto-LM detection state (GUI integration findings T1.2) -----
    // Two failure modes promote `enable_lm` to true mid-solve:
    //
    // 1. **Singular factorize.** The combined Jacobian is numerically
    //    rank-deficient. The user described this as the
    //    `PwlStateSpaceCache: numerically singular` symptom on a
    //    multi-stage switched topology (e.g. boost MOSFET at 65 kHz +
    //    a VSI at 20 kHz). LM with λ·I diagonal bump cures it.
    //
    // 2. **Near-miss stall.** Newton hits residual ≈ 0 (well below
    //    `tol_res`) but `||dx||` plateaus above `tol_dx`. Indicates
    //    a flat valley in the solution manifold — Newton's full step
    //    overshoots and walks the valley without progressing. LM's
    //    diagonal damping curls the step back toward the descent
    //    direction.
    //
    // Pre-fix the user had to set `enable_newton_lm=True` manually on
    // these topologies (plus often a physical RC snubber). After this
    // change, default settings recover automatically.
    constexpr Size kNearMissStreak = Size{3};
    Size near_miss_streak = Size{0};
    bool lm_finish_failed = false;   // a plain finishing step's factor failed

    // Residual of the PREVIOUS iteration, for the line-search
    // auto-promotion above. Infinity on the first pass so it never
    // fires before there is something to compare against.
    Real prev_baseline_norm = std::numeric_limits<Real>::infinity();
    bool bt_deep = false;   // a line search of this solve already failed: see the backtrack

    for (Size iter = 0; iter < max_iters; ++iter) {
        // Defense-in-depth (audit 2026-05 critic): a non-finite iterate means
        // a NaN/Inf entered the system — e.g. a bad device parameter that
        // slipped past the builder gate, or an ill-conditioned step. A NaN
        // compares false against every tolerance below, so without this guard
        // the loop would silently burn to max_iters (or grow LM's λ to the
        // limit) and report a misleading error. Fail loudly and diagnosably.
        if (!x.allFinite()) {
            NewtonFailure f;
            f.kind = NewtonFailure::Kind::NonFiniteState;
            f.iter = iter;
            report(f);
            return;
        }

        ++w.iterations;
        // 1. Refresh nonlinear contributions at current x.
        const Real nl_residual_norm =
            refresh(x, J_nl, f_nl, graph, pool);
        sparse::compress_in_place(J_nl);

        // 2. Combined J = J_lin + J_nl, in place on the workspace's
        //    union pattern (bit-equal to `J = seg.J; J += J_nl`).
        //    A caller's uncompressed `seg.J` is compressed in a copy,
        //    as the old path did.
        std::optional<sparse::Matrix> L_compressed;   // see local_ws
        const sparse::Matrix* L = &seg.J;
        if (!seg.J.isCompressed()) {
            L_compressed.emplace(seg.J);
            L_compressed->makeCompressed();
            L = &*L_compressed;
        }
        const bool reuse_analysis = w.combine(*L, J_nl);
        const sparse::Matrix& J_combined = w.J;

        // 3. Build combined f(x) = J_lin·x + (b_constant +
        //    b_extra) + f_nl — the product into a hoisted buffer
        //    first, then the additions in the original order.
        w.jx.noalias() = seg.J * x;
        Vector& f_combined = w.f;
        f_combined = w.jx + seg.b_constant + b_extra + f_nl;

        // Companion guard: catch a NaN/Inf that entered via the nonlinear
        // refresh (f_nl) or b_extra even when x itself is still finite —
        // otherwise it silently corrupts the convergence/LM/line-search tests.
        if (!f_combined.allFinite()) {
            // Name WHERE the NaN entered — on a big converter the
            // first non-finite row is usually the offending device
            // itself (v2.0 Phase 1 diagnostics parity).
            Index bad = kInvalidIndex;
            for (Index i = 0; i < static_cast<Index>(f_combined.size());
                 ++i) {
                if (!std::isfinite(f_combined[i])) { bad = i; break; }
            }
            NewtonFailure f;
            f.kind = NewtonFailure::Kind::NonFiniteResidual;
            f.iter = iter;
            f.row_res = bad;
            report(f);
            return;
        }

        (void)nl_residual_norm;   // diagnostic only
        // Roundoff acceptance: the row scale is taken HERE, at the start
        // state of the call (iteration 0: the step's start or its warm
        // start) and the step's sources, never at the iterate the check
        // runs on. Read at a diverging iterate it grew with |x| and let a
        // 2.4e13 A state through (ll16_flyback_closed_loop on pwl).
        if (ro_on && !ro_scaled) {
            // noalias + a separate J_nl product: the sums of the aliased temporaries, in the
            // same order (bit-identical), into workspace buffers.
            w.ro_ax0 = x.cwiseAbs();
            w.ro_scale.noalias() = L->cwiseAbs() * w.ro_ax0;
            w.ro_scale += seg.b_constant.cwiseAbs() + b_extra.cwiseAbs()
                        + f_nl.cwiseAbs();
            if (J_nl.nonZeros() > 0) {
                w.ro_tmp.noalias() = J_nl.cwiseAbs() * w.ro_ax0;
                w.ro_scale += w.ro_tmp;
            }
            w.ro_x0_inf = x.size() == 0 ? Real{0} : x.cwiseAbs().maxCoeff();
            ro_scaled = true;
        }
        const Real baseline_norm =
            f_combined.lpNorm<Eigen::Infinity>();

        // v2.0 Phase 2 — auto-promote LINE SEARCH, the way LM is
        // auto-promoted below.
        //
        // The trigger is the one condition backtracking exists for
        // and the one neither LM trigger sees: a full Newton step
        // that made the residual WORSE. LM promotes on a singular
        // factorize or on a near-miss stall (residual already tiny,
        // ||dx|| plateaued), so a plainly DIVERGING Newton falls
        // through both and the run dies.
        //
        // Promoting instead of defaulting line search on is
        // deliberate: measured on a mains rectifier, backtracking
        // from the first iteration costs ~30 % on a run that never
        // needed it, while this comparison costs nothing. It
        // recovered 6 of 11 failing (voltage, sharpness, dt)
        // combinations, and on runs that already converged it moved
        // the answer by 1.2e-12 on a 170 V scale — line search
        // changes the PATH to the root, not the root.
        if (!enable_line_search && !enable_lm && iter > 0 &&
            std::isfinite(prev_baseline_norm) &&
            baseline_norm > prev_baseline_norm) {
            enable_line_search = true;
        }
        prev_baseline_norm = baseline_norm;

        // 4. Solve for `dx`. The strategy depends on which
        //    globalization is active:
        //      * Plain Newton (default): solve J · dx = -f once,
        //        accept α = 1.
        //      * Line search: solve once with α = 1, backtrack
        //        α if residual worsens.
        //      * LM: build J_lm = J + λ·I, solve, accept-and-
        //        shrink-λ if residual drops, else grow λ and
        //        retry.
        Real alpha = Real{1};
        last_step_plain = false;
        // Requested LM finishes with plain steps once the residual is under
        // tol_res: a damped step understates the error (a voltage source's
        // row, zero on the diagonal, read 1.9992 V for 2 V at ||dx|| < 1e-4),
        // and LM's L2 objective trades volt rows against ampere rows. The
        // plain step's dx is the error the convergence test reads.
        // The residual's tolerance is the plain exit's scale-relative one (below): at h_min the
        // shockley buck's Vin row reads |b| = 8e10 (2L/h) and its residual floor 0.30 A, so the
        // absolute tol_res was never met, the damped steps stalled (λ·I on the source's zero
        // diagonal) and trbdf2 aborted at 15 us, where the plain run converges on the same step.
        const Real res_scale = !lm_requested ? Real{1} : std::max({
            Real{1}, x.size() == 0 ? Real{0} : x.cwiseAbs().maxCoeff(),
            seg.b_constant.size() == 0 ? Real{0} : seg.b_constant.cwiseAbs().maxCoeff(),
            b_extra.size() == 0 ? Real{0} : b_extra.cwiseAbs().maxCoeff()});
        const bool lm_now = enable_lm
            && !(lm_requested && !lm_finish_failed && baseline_norm < tol_res * res_scale);
        if (lm_now) {
            // LM inner loop. Acceptance uses the L2 norm of f
            // (the natural LM objective ||f||₂²) since the
            // infinity norm can plateau when the worst residual
            // row is stable.
            const Real baseline_l2 = f_combined.norm();
            // Requested LM converges only on BOTH tests, as the plain step
            // does: a small residual alone says nothing on a row a 1e-9 S
            // off-state conductance holds (1e-9 A there is a volt; a six-step
            // drive's boost island stopped 0.43 V off at the first step, and
            // 62 V off with tol_newton_res = 1e-5). LM PROMOTED from a plain
            // solve keeps the residual-only exit (update-3.0-follow-ups 13.28:
            // tightening it moved shockbuck_trbdf2 and runs with LM off).
            const auto converged_here = [&] {
                last_res_norm = baseline_norm;
                if (roundoff != nullptr) roundoff->consecutive = 0;
            };
            if (baseline_norm < tol_res && (!lm_requested || last_dx_norm < tol_dx)) {
                if (!lm_requested) last_dx_norm = Real{0};
                converged_here();
                // a damped step's dx understates the error: retaken plain as at the floor
                if (lm_requested && !last_step_plain) floor_accept(false);
                return;
            }
            sparse::Matrix& J_nl_trial = w.J_nl_trial;
            if (J_nl_trial.rows() != static_cast<Index>(n)) {
                J_nl_trial.resize(static_cast<Index>(n), static_cast<Index>(n));
            }
            sparse::zero_keep_pattern(J_nl_trial);
            Vector& f_nl_trial = w.f_nl_trial;
            f_nl_trial.setZero(static_cast<Index>(n));
            bool accepted = false;
            for (Size attempt = 0;
                 attempt < lm_max_attempts;
                 ++attempt) {
                // Build J_lm = J_combined + λ·I by copying and
                // bumping the diagonal.
                sparse::Matrix J_lm = J_combined;
                for (Index i = 0; i < J_lm.rows(); ++i) {
                    J_lm.coeffRef(i, i) += lm_lambda;
                }
                sparse::compress_in_place(J_lm);
                ++w.lm_attempts;
                auto lm_solver = sparse::make_default_solver();
                if (!lm_solver->analyze(J_lm) ||
                    !lm_solver->factorize(J_lm)) {
                    // Singular at this λ — grow and retry.
                    lm_lambda *= lm_grow;
                    if (lm_lambda > lm_max && baseline_norm < tol_res) {
                        converged_here();   // at its floor: nothing improves it
                        floor_accept();
                        return;
                    }
                    if (lm_lambda > lm_max) {
                        throw std::runtime_error(std::format(
                            "solve_with_newton (LM): factor "
                            "failed at λ = {}",
                            lm_lambda));
                    }
                    continue;
                }
                Vector lm_neg_f = -f_combined;
                lm_solver->solve(lm_neg_f, dx);
                Vector& x_trial = w.x_trial;
                x_trial = x + dx;
                (void)refresh(x_trial, J_nl_trial, f_nl_trial,
                               graph, pool);
                sparse::compress_in_place(J_nl_trial);   // see J_nl_trial
                Vector& f_trial = w.f_trial;
                f_trial =
                    seg.J * x_trial + seg.b_constant +
                    b_extra + f_nl_trial;
                // Accept when the trial residual is no worse
                // than the baseline (with a tiny tolerance for
                // FP noise — near-converged residuals can
                // differ in the lowest bits between iterations).
                if (f_trial.norm() <= baseline_l2 * Real{1.0001}) {
                    // Accept; shrink λ.
                    accepted = true;
                    lm_lambda = std::max(lm_lambda * lm_shrink,
                                          lm_min);
                    break;
                }
                // Reject; grow λ.
                lm_lambda *= lm_grow;
                if (lm_lambda > lm_max && baseline_norm < tol_res) {
                    converged_here();   // at its floor: nothing improves it
                    floor_accept();
                    return;
                }
                if (lm_lambda > lm_max) {
                    throw std::runtime_error(std::format(
                        "solve_with_newton (LM): λ exceeded "
                        "limit at iter {}",
                        iter));
                }
            }
            if (!accepted && baseline_norm < tol_res) {
                converged_here();   // at its floor: nothing improves it
                floor_accept();
                return;
            }
            if (!accepted) {
                throw std::runtime_error(std::format(
                    "solve_with_newton (LM): no improving step at "
                    "iter {} — worst residuals: {}",
                    iter,
                    top_entries_by_name(graph, pool, f_combined)));
            }
        } else {
            // Plain Newton + optional line search. One analysis per
            // pattern, reused while the pattern holds (stage A1).
            if (!reuse_analysis || !w.solver) {
                w.solver = sparse::make_default_solver(n, w.backend);
                w.forget_factor();
                ++w.analyses;
                const bool analyzed = w.analyze(J_combined, J_nl);
                if (!analyzed && enable_lm) {
                    w.solver.reset();          // a finishing step: LM keeps it
                    lm_finish_failed = true;
                    continue;
                }
                if (!analyzed) {
                    auto& solver = w.solver;
                    std::string msg = std::format(
                        "solve_with_newton: combined matrix is "
                        "structurally singular at iter {}{}",
                        iter,
                        explain_singular(graph, pool, J_combined,
                                          solver.get()));
                    w.solver.reset();
                    throw std::runtime_error(msg);
                }
            }
            auto& solver = w.solver;
            if (!w.factorize_or_reuse(J_combined)) {
                // Auto-LM promotion (GUI integration findings T1.2):
                // numerically singular Jacobian usually means a
                // multi-stage switched topology hit a mask combo
                // where multiple switches commutate together and
                // a regularized solve is needed. Instead of
                // throwing, flip into LM mode and retry this
                // iteration via `continue` — the LM branch above
                // builds J_lm = J + λ·I, which restores full rank.
                if (enable_lm) lm_finish_failed = true;   // finish damped
                enable_lm = true;
                continue;
            }
            Vector& neg_f = w.neg_f;
            neg_f = -f_combined;
            solver->solve(neg_f, dx);
            last_step_plain = true;

            // A full step already under the round-off dx cap (dx_rel_max of
            // the start state) is taken whole on the variable-step engine:
            // backtracking it only measures rounding. A clamp-less
            // flyback's output diode turning off at h_min (sec2 9.8 V ->
            // -7.34e5 V in one solve, the node then unresolvable): the line
            // search, promoted by a residual rising from 1.205e-4 to
            // 1.221e-4 A on a row whose rounding floor is 8.7e-4 A, halved
            // every later step down to the round-off cycle (45 iterations)
            // and then cut the cycle's 1.5e-5 V steps to 4.8e-8 V, which the
            // acceptance windows read as still contracting: the solve was
            // declined at h_min. Path only; the fixed engine is unchanged.
            // The cap is relative to the LARGEST start component, so beside an
            // unrelated 1 MV node a 1 V junction step also skips the search; a
            // per-component cap was not adopted: no case where this hurts was
            // found (a two-diode rectifier beside 1 MV / 100 MV: bit-identical,
            // review 2026-12-11) and each variant needs the flyback draw counts.
            const bool step_at_cap = roundoff != nullptr && roundoff->enabled
                && roundoff->cap_by_row_rounding && ro_scaled && dx.size() > 0
                && dx.cwiseAbs().maxCoeff()
                       <= roundoff->dx_rel_max * std::max(Real{1}, w.ro_x0_inf);
            if (enable_line_search && !step_at_cap) {
                sparse::Matrix& J_nl_trial = w.J_nl_trial;
                if (J_nl_trial.rows() != static_cast<Index>(n)) {
                    J_nl_trial.resize(static_cast<Index>(n),
                                      static_cast<Index>(n));
                }
                sparse::zero_keep_pattern(J_nl_trial);
                Vector& f_nl_trial = w.f_nl_trial;
                f_nl_trial.setZero(static_cast<Index>(n));
                bool accepted = false;
                // 8 halvings, then the full step. With w.deep_backtrack (transient run workspaces)
                // a solve whose search already failed may halve 32 times: an emitter-follower IGBT's
                // logistic channel (kappa 10-100, width ~0.1 V) beside only h/(2L) proposes 2e6 V
                // steps that 1/256 never shrinks, and the full step 2-cycled (trbdf2 diode probe,
                // ground-referenced gate buck; pwl's buck_igbt at 7.8e-6 s). Not global: 32 from the
                // first search crawls along a residual floor (kappa 20 rectifier: alpha 2.4e-4 .. 9.3e-10 at ||f|| 3.080e-2, 200 iterations,
                // abort) and 32 after a failed search broke the gmin-stepped DC operating point.
                const Size bt_max = bt_deep && w.deep_backtrack ? Size{32} : Size{8};
                for (Size bt = 0; bt < bt_max; ++bt) {
                    Vector& x_trial = w.x_trial;
                    x_trial = x + alpha * dx;
                    (void)refresh(x_trial, J_nl_trial, f_nl_trial,
                                   graph, pool);
                    sparse::compress_in_place(J_nl_trial);   // see J_nl_trial
                    Vector& f_trial = w.f_trial;
                    f_trial =
                        seg.J * x_trial + seg.b_constant +
                        b_extra + f_nl_trial;
                    if (f_trial.lpNorm<Eigen::Infinity>() <
                            baseline_norm) {
                        accepted = true;
                        break;
                    }
                    alpha *= Real{0.5};
                }
                if (!accepted) {
                    alpha = Real{1};
                    bt_deep = true;
                }
            }
        }
        if (ro_on) {
            w.ro_f = f_combined;
            w.ro_x = x;
            ro_set = true;
        }
        x += alpha * dx;

        // 6. Convergence check. We use the MNA residual norm
        //    `||f_combined||_inf` only — `nl_residual_norm`
        //    (returned by the refresh) is the magnitude of the
        //    device CURRENTS, not a residual, and at convergence
        //    the currents are typically O(mA-A), not zero.
        // v2.0 Phase 1 (audit finding
        // `singular-errors-dont-name-the-node`): keep the ARGMAX, not
        // just the magnitude. `lpNorm<Infinity>()` throws away the
        // one piece of information a stuck user actually needs —
        // WHERE the residual lives. maxCoeff(&idx) costs the same
        // pass and yields an original MNA row index (no permutation
        // is involved: f_combined and dx are in state-vector space),
        // which `pwl::row_label` turns into "node sw3_e".
        //
        // Eigen defines lpNorm<Infinity>() as exactly
        // `cwiseAbs().maxCoeff()` (Core/Dot.h) — with ONE extra
        // guard: it short-circuits a size-0 vector to 0 instead of
        // calling maxCoeff, which asserts on an empty input. Keep
        // that guard so this stays a strictly value-preserving
        // change for every input the old code accepted.
        Eigen::Index dx_at = 0;
        Eigen::Index res_at = 0;
        last_dx_norm  = dx.size() == 0
            ? Real{0}
            : (alpha * dx).cwiseAbs().maxCoeff(&dx_at);
        last_res_norm = f_combined.size() == 0
            ? Real{0}
            : f_combined.cwiseAbs().maxCoeff(&res_at);
        worst_dx_row  = dx.size() == 0
            ? kInvalidIndex : static_cast<Index>(dx_at);
        worst_res_row = f_combined.size() == 0
            ? kInvalidIndex : static_cast<Index>(res_at);
        if (ro_on) {
            ro_ring[ro_n & (2 * kRoWindow - 1)] = last_dx_norm;
            ++ro_n;
            if (roundoff->cap_by_row_rounding && ro_set && ro_scaled
                && ro_n >= 2 * kRoMinSplit
                && last_dx_norm <= roundoff->dx_rel_max * std::max(Real{1}, w.ro_x0_inf)
                && ro_stagnated_now()) {
                Real om = Real{0};
                Index om_row = kInvalidIndex;
                for (Index i = 0; i < static_cast<Index>(n); ++i) {
                    const Real fi = std::abs(w.ro_f[i]), sc = w.ro_scale[i];
                    const Real be = fi <= tol_res ? Real{0} : sc > Real{0} ? fi / sc
                        : (fi == Real{0} ? Real{0} : std::numeric_limits<Real>::infinity());
                    if (be > om) { om = be; om_row = i; }
                }
                if (om <= roundoff->omega_max) {
                    w.ro_cand = w.ro_x;
                    ro_have_cand = true;
                    ro_cand_omega = om;
                    ro_cand_row = om_row;
                }
            }
        }
        // The absolute step test, or the declared-nominal one (newton_nominal_dx_ok).
        const bool dx_ok = last_dx_norm < tol_dx
            || (w.dx_scale.size() != 0
                // (the island rule reads w.J: only for a step solved with that J, not LM's J + lambda I)
                && newton_nominal_dx_ok(w, x, dx, alpha, tol_dx,
                                        last_step_plain ? static_cast<Index>(graph.num_nodes()) : Index{0}));
        if (dx_ok && last_res_norm < tol_res) {
            if (roundoff != nullptr) roundoff->consecutive = 0;
            if (w.dx_scale.size() != 0) newton_nominal_record_peak(w, x);
            return;
        }
        // SCALE-RELATIVE residual acceptance. `tol_res` is
        // ABSOLUTE, and a residual is a current: on a converter
        // with kV nodes and kA branch currents, machine epsilon
        // alone puts it near 1e-9, so an absolute 1e-9 can be
        // unreachable no matter how good the answer is. Measured:
        // an ideal-Shockley flyback with a kV leakage spike where
        // ||dx|| had converged to 6.8e-14 — the iterate was exact
        // to fourteen digits — while ||residual|| plateaued at
        // 7.5e-9, which is 6e-12 RELATIVE to the equations' own
        // scale. The fixed engine aborted that circuit even split
        // into 64 sub-steps.
        //
        // So: accept when dx has converged AND the residual is at
        // the noise floor of the system's own magnitudes. The
        // scale is the largest |entry| of the iterate and of the
        // assembled RHS terms, which is what the residual is a
        // difference OF. This can only make runs that used to abort succeed;
        // it never loosens the dx criterion, which is the one that
        // says the ANSWER stopped moving (dx_ok: the absolute test, or the
        // declared-nominal one above).
        if (dx_ok) {
            const Real scale = std::max({
                Real{1},
                x.size() == 0 ? Real{0} : x.cwiseAbs().maxCoeff(),
                seg.b_constant.size() == 0
                    ? Real{0}
                    : seg.b_constant.cwiseAbs().maxCoeff(),
                b_extra.size() == 0
                    ? Real{0}
                    : b_extra.cwiseAbs().maxCoeff()});
            if (last_res_norm < tol_res * scale) {
                if (roundoff != nullptr) roundoff->consecutive = 0;
                return;
            }
        }
        // Auto-LM promotion #2: near-miss stall (GUI T1.2).
        // Residual is essentially zero (we're at a fixed point of f)
        // but `dx` plateaus above `tol_dx` — Newton's full step
        // overshoots a flat valley in the solution manifold and
        // ping-pongs without progressing. Diagnostic the user
        // reported: `||residual||_inf ≈ 1e-13`,
        // `||dx||_inf ≈ 4e-6`. LM's diagonal damping curls the
        // step back toward the descent direction. Promote after a
        // consecutive streak so a single off-iter doesn't trigger.
        if (!enable_lm
                && last_res_norm < tol_res
                && last_dx_norm >= tol_dx) {
            ++near_miss_streak;
            if (near_miss_streak >= kNearMissStreak) {
                enable_lm = true;
            }
        } else if (lm_requested && last_step_plain
                   && last_res_norm < tol_res && last_dx_norm >= tol_dx) {
            // Requested LM's plain finishing steps stalled the same way: the
            // undamped step put x at its round-off (a 1e-9 S island beside
            // 100 S rows resolves to ~1e-6 V, not tol_dx), so the solve ends
            // where the promoted path above ends it (373 budget-length
            // round-off accepts on the six-step drive otherwise).
            if (++near_miss_streak >= kNearMissStreak) {
                floor_accept();
                return;
            }
        } else {
            near_miss_streak = Size{0};
        }
    }

    // Budget exhausted. Transient callers may accept x_k (the iterate
    // whose residual is checked, not x_k + dx_k) when ||dx|| neither
    // improved by 4 nor grew by 2 between two windows of iterations (a
    // two-sided stagnation test), ||dx_k|| <= 1e-6 of the START
    // state, and every row's residual at x_k is within omega_max of the
    // magnitudes that row sums at the START state (Oettli-Prager backward
    // error against the call's own scale). Nothing taken from the iterate
    // can make the test easier as the iterate diverges. The absolute
    // tol_dx stays the test everywhere else.
    // Requested LM that spent the budget damped (ll16 at 4.75e-5 s: residual 5.5e5 A at the
    // drain after 50 iterations, where the run without LM converges) is retaken plain from the
    // state it started at, as at its floor; a retake that fails keeps the LM failure.
    if (lm_requested) {
        Vector x_lm = x;
        // the round-off acceptance below judges LM's own last iterate: the retake runs on
        // the same workspace, so its fields are restored if the retake fails (it would
        // otherwise judge the retake's residual and commit the retake's iterate, w.ro_x)
        Vector ro_f = w.ro_f, ro_x = w.ro_x, ro_scale = w.ro_scale, ro_cand = w.ro_cand;
        const Real ro_x0_inf = w.ro_x0_inf;
        x = x_in;
        NewtonFailure f2;
        bool ok = false;
        try {
            solve_with_newton_in_place(seg, refresh, graph, pool, x, b_extra, max_iters, tol_dx,
                                       tol_res, line_search_in, false, &w, roundoff, &f2);
            ok = f2.kind == NewtonFailure::Kind::None;
        } catch (const std::exception&) {
            ok = false;
        }
        if (ok) {
            ++w.lm_plain_retakes;
            return;
        }
        x = std::move(x_lm);
        w.ro_f = std::move(ro_f);
        w.ro_x = std::move(ro_x);
        w.ro_scale = std::move(ro_scale);
        w.ro_cand = std::move(ro_cand);
        w.ro_x0_inf = ro_x0_inf;
    }
    NewtonFailure nf;   // the failure, its round-off note filled below
    nf.kind = NewtonFailure::Kind::NotConverged;
    if (ro_on && ro_set && ro_scaled) {
        const Vector& ro_f = w.ro_f;
        // No improvement, judged over two WINDOWS of k steps (DECISIONS
        // 11): the smallest ||dx|| of the newer window (the last k) is not
        // 4x below the smallest of the older one (the k before), and its
        // largest is not over twice the older's (a limit cycle repeats its
        // maxima; a diverging iterate does not). A roundoff limit cycle of
        // period <= k repeats its minimum in both windows; convergence at
        // any rate r < 4^(-1/k) cuts it by 4. Stagnated if that holds for
        // SOME split k from min(8, kw) to kw = min(16, iterations/2): one
        // fixed k = kw read a solve that converged and then sat at the floor
        // for 15 iterations as "still contracting" (its older window held
        // the convergence), and a single low ||dx|| inside a cycle likewise
        // (ll13_active_clamp_forward, DECISIONS 11 amendment). Every k >= 8
        // still declines a monotone rate r < 4^(-1/8) = 0.84.
        Real ro_dx[2 * kRoWindow];   // newest first
        for (int k = 0; k < 2 * kRoWindow; ++k) {
            ro_dx[k] = k < ro_n ? ro_ring[(ro_n - 1 - k) & (2 * kRoWindow - 1)]
                                : std::numeric_limits<Real>::infinity();
        }
        const int kw = std::min(kRoWindow, ro_n / 2);
        Real b_new = std::numeric_limits<Real>::infinity(), b_old = b_new;
        Real m_new = 0, m_old = 0;
        bool stagnated = false;
        for (int kk = kw; kk >= std::max(2, std::min(kRoMinSplit, kw)); --kk) {
            Real bn = std::numeric_limits<Real>::infinity(), bo = bn;
            Real mn = 0, mo = 0;
            for (int k = 0; k < kk; ++k) {
                bn = std::min(bn, ro_dx[k]);
                mn = std::max(mn, ro_dx[k]);
                bo = std::min(bo, ro_dx[kk + k]);
                mo = std::max(mo, ro_dx[kk + k]);
            }
            if (kk == kw) {   // the full windows, for the decline message
                b_new = bn; b_old = bo; m_new = mn; m_old = mo;
            }
            if (bn >= Real{0.25} * bo && mn <= Real{2} * mo) {
                stagnated = true;
                break;
            }
        }
        const bool growing = kw >= 2 && !(m_new <= Real{2} * m_old);
        const Real dx_cap = roundoff->dx_rel_max
            * std::max(Real{1}, w.ro_x0_inf);
        Real omega = Real{0};
        Index row = kInvalidIndex;
        auto backward_error = [&](const Vector& scale) {
            omega = Real{0};
            row = kInvalidIndex;
            for (Index i = 0; i < static_cast<Index>(n); ++i) {
                const Real fi = std::abs(ro_f[i]);
                // A row inside the absolute residual test is converged as the plain
                // test reads it: only the dx test failed, and that is what this
                // acceptance judges. Its own scale can be far below any resolvable
                // current: ll11's rectifier node sec2 at 1e-27 A read 1.6e-31 A as
                // 4.5e4 eps, declined down to h_min, and the run aborted.
                const Real be = fi <= tol_res ? Real{0} : scale[i] > Real{0}
                    ? fi / scale[i]
                    : (fi == Real{0} ? Real{0}
                                     : std::numeric_limits<Real>::infinity());
                if (be > omega) {
                    omega = be;
                    row = i;
                }
            }
        };
        backward_error(w.ro_scale);
        // The dx cap, per component, also passes an entry whose step is
        // below the change an omega_max perturbation of each row's terms
        // makes in it: omega_max |J^-1| min(s_0, s_k), the SMALLER of the
        // row's magnitudes at the start state and at x_k (a start inflated
        // by a far-off warm start cannot widen it), estimated from below as
        // for the own-scale bound. Where s_k >= s_0 it is implied by the
        // backward-error test; it is a guard of its own only where the
        // iterate's terms are smaller than the start's. Two electro-thermal
        // loss ports at a 4e-15 s step: 2 C_th/h = 5e11 S puts 1.4e13 terms in the ambient row, whose
        // rounding leaves the ambient source current 0.02 A unresolvable,
        // and ||dx|| sat at 6.1e-5 A (stagnated, 0.95 eps backward error)
        // against a cap of 1e-6·48 V: declined down to h_min, the run
        // aborted. A well-scaled row's bound is below the cap and changes
        // nothing; DC solves never reach this test.
        bool dx_capped = ro_dx[0] <= dx_cap;
        if (!dx_capped && roundoff->cap_by_row_rounding && stagnated
            && last_step_plain && w.solver && w.solver->is_factorized()) {
            Vector& y1 = w.f_trial;
            Vector& y2 = w.x_trial;
            Vector& r = w.neg_f;
            const Vector axk = w.ro_x.cwiseAbs();
            r = seg.J.cwiseAbs() * axk;
            r += seg.b_constant.cwiseAbs() + b_extra.cwiseAbs() + f_nl.cwiseAbs();
            if (J_nl.nonZeros() > 0) r += J_nl.cwiseAbs() * axk;
            r = r.cwiseMin(w.ro_scale);
            y1.setZero(static_cast<Index>(n));
            y2.setZero(static_cast<Index>(n));
            w.solver->solve(r, y1);
            for (Index i = 1; i < r.size(); i += 2) r[i] = -r[i];
            w.solver->solve(r, y2);
            dx_capped = true;
            for (Index i = 0; i < static_cast<Index>(n) && dx_capped; ++i) {
                const Real d = std::abs(dx[i]);
                dx_capped = d <= dx_cap
                    || d <= roundoff->omega_max
                               * std::max(std::abs(y1[i]), std::abs(y2[i]));
            }
        }
        bool own_scale = false;
        // A FLOATING-POINT FIXED POINT (DECISIONS 12): every component of
        // the last Newton step is within the absolute tol_dx or within
        // 4 eps of the iterate's own value, so no update can move x_k any
        // more. Its rows are then also judged at x_k's own magnitudes (the
        // larger of the two scales per row). ll13_active_clamp_forward: a
        // dead time drives 40 A into roff = 1e7, the drain and secondary
        // reach 3.8e8 V within the solve, ||dx|| sits at 4.66e-9 V (below
        // one ulp, 6e-8 V) and a 1 kS diode row between two such nodes
        // leaves 2.4e-5 A of cancellation: 0.1 eps of its magnitudes at
        // x_k, 1e6 eps of the start state's (before the spike), declined
        // down to h_min. A diverging iterate never takes a step at its own
        // rounding (10a stands for it); the stagnation windows and the dx
        // cap still apply.
        // Every component of the last step within tol_dx, 4 eps of its own
        // value, or the rounding propagated to it (below); `sk` receives
        // x_k's own row magnitudes.
        Vector sk;
        const auto step_at_own_rounding = [&]() {
            bool fixed_point = true;
            for (Index i = 0; i < static_cast<Index>(n); ++i) {
                const Real d = std::abs(dx[i]);
                if (!(d <= tol_dx
                      || d <= Real{4} * std::numeric_limits<Real>::epsilon()
                                  * std::abs(w.ro_x[i]))) {
                    fixed_point = false;
                    break;
                }
            }
            const Vector axk = w.ro_x.cwiseAbs();
            sk = seg.J.cwiseAbs() * axk;
            sk += seg.b_constant.cwiseAbs() + b_extra.cwiseAbs() + f_nl.cwiseAbs();
            if (J_nl.nonZeros() > 0) sk += J_nl.cwiseAbs() * axk;
            // A component can also sit at the rounding PROPAGATED to it: a
            // current fixed by rows of 1e8 V terms (ll13's Vin branch: 13 A
            // moving 3.7e-9 A, 2e6 of its own ulps) or a node of a nearly
            // singular 2L/h system (1.08e8 V moving 48 eps at h = 1.8e-17 s)
            // cannot do better than the change an omega_max perturbation of
            // each row's own terms makes in it: omega_max |J^-1| sk. That
            // bound is estimated from J(x_k)'s factor as max |J^-1 (±sk)|
            // (all-positive and alternating signs; an estimate from BELOW,
            // so the test is never looser than the true bound). With
            // dx = -J^-1 f this is nearly implied by the backward-error test
            // below, which still decides; the guards against a drifting
            // iterate stay the stagnation windows and the dx cap. Two
            // solves, only here, on a budget-exhausted stagnated solve.
            if (!fixed_point && last_step_plain && w.solver
                && w.solver->is_factorized()) {
                Vector& y1 = w.f_trial;
                Vector& y2 = w.x_trial;
                Vector& r = w.neg_f;
                r = sk;
                y1.setZero(static_cast<Index>(n));
                y2.setZero(static_cast<Index>(n));
                w.solver->solve(r, y1);
                for (Index i = 1; i < r.size(); i += 2) r[i] = -r[i];
                w.solver->solve(r, y2);
                fixed_point = true;
                for (Index i = 0; i < static_cast<Index>(n); ++i) {
                    const Real d = std::abs(dx[i]);
                    if (!(d <= tol_dx
                          || d <= Real{4} * std::numeric_limits<Real>::epsilon()
                                      * std::abs(w.ro_x[i])
                          || d <= roundoff->omega_max
                                      * std::max(std::abs(y1[i]), std::abs(y2[i])))) {
                        fixed_point = false;
                        break;
                    }
                }
            }
            return fixed_point;
        };
        if (roundoff->judge_own_scale && stagnated && dx_capped
            && !(omega <= roundoff->omega_max)) {
            const bool fixed_point = step_at_own_rounding();
            if (fixed_point) {
                backward_error(sk.cwiseMax(w.ro_scale));
                own_scale = true;
            }
        }
        const bool take_cand = !(stagnated && dx_capped && omega <= roundoff->omega_max)
                               && ro_have_cand;
        if (take_cand) {
            omega = ro_cand_omega;
            row = ro_cand_row;
            own_scale = false;
        }
        if ((stagnated && dx_capped
             && omega <= roundoff->omega_max) || take_cand) {
            // RUN BUDGET. An accept whose last step is, in every component,
            // within the rounding propagated to it (the floating-point fixed
            // point above, own_scale or tested here) is as converged as the
            // arithmetic allows: the absolute test it missed asks for a step
            // under tol_dx where rounding alone moves that component by more.
            // It is not counted (nor does it reset the run). The variable-step
            // engine only; derivation: add-newton-roundoff-acceptance design.md D6.
            const bool counted = !(roundoff->cap_by_row_rounding && !take_cand
                                   && (own_scale || step_at_own_rounding()));
            if (counted && roundoff->consecutive + 1 > roundoff->max_consecutive) {
                throw NewtonRoundoffBudgetExceeded(std::format(
                    "solve_with_newton: {} consecutive Newton solves ended "
                    "at the iteration budget and would each have been "
                    "accepted at round-off level (worst row {} at {}, "
                    "backward error {:.2g} eps; {} accepted in this run). "
                    "Round-off acceptance is for isolated solves; a run of "
                    "them means the solver is not tracking this state. "
                    "Check the initial state and the device named, and "
                    "cross-check on the other transient engine.",
                    roundoff->consecutive + 1,
                    row_equation_label(graph, pool, row), row,
                    omega / std::numeric_limits<Real>::epsilon(),
                    roundoff->total));
            }
            x = take_cand ? w.ro_cand : w.ro_x;
            roundoff->accepted = true;
            roundoff->fixed_point = own_scale;
            roundoff->omega = omega;
            roundoff->row = row;
            if (counted) ++roundoff->consecutive;
            ++roundoff->total;
            roundoff->longest = std::max(roundoff->longest,
                                         roundoff->consecutive);
            return;
        }
        nf.ro = kw < 2 ? 1 : 2;
        nf.ro_omega = omega;
        nf.ro_row = row;
        nf.ro_omega_max = roundoff->omega_max;
        nf.ro_dx_capped = dx_capped;
        nf.ro_n = ro_n;
        nf.ro_stagnated = stagnated;
        nf.ro_growing = growing;
        nf.ro_kmin = std::min(kRoMinSplit, kw);
        nf.ro_kw = kw;
        nf.ro_b_new = b_new;
        nf.ro_m_new = m_new;
        nf.ro_b_old = b_old;
        nf.ro_m_old = m_old;
    }

    if (direct_retry()) return;

    // Report the norms RELATIVE to the circuit's own scale as well as
    // absolutely. `tol_dx` and `tol_res` are absolute, deliberately —
    // an absolute step test is what keeps Newton off a spurious branch
    // of a multi-root system, and making it relative was measured to
    // let the DC cascade stop 10.67 V from the homotopy's answer. But
    // an absolute 1e-9 on a 300 V converter switching at kilohertz is
    // 3e-12 relative, which no Jacobian delivers, and the user staring
    // at "1.0e-06" has no way to tell whether that is a real
    // non-convergence or a tolerance that does not fit their circuit.
    // So the message gives both — and it must NOT tell them to loosen
    // the tolerances when the relative figures look converged. It
    // used to, and following it was measured to be a 4.3x wrong
    // answer: the snubbed flyback of test_saturable_transformer.py
    // aborts at h_min on TR-BDF2, and with tol_newton_dx = 1e-5 /
    // tol_newton_res = 1e-4 it "completes" at V_out = 3.53 V against
    // 15.31 V on engine='pwl', dt = 1e-8. Point at the device and at
    // the OTHER engine as a cross-check instead. Do not prescribe a
    // dt direction here: on the fixed engine the documented Newton
    // failure (a floating subnet's potential) gets WORSE with a smaller dt, and
    // run_transient adds its own engine-specific note.
    const Real x_scale = std::max(
        Real{1}, x.size() == 0 ? Real{0} : x.cwiseAbs().maxCoeff());
    const Real rhs_scale = std::max({
        Real{1},
        seg.b_constant.size() == 0 ? Real{0}
                                   : seg.b_constant.cwiseAbs().maxCoeff(),
        b_extra.size() == 0 ? Real{0} : b_extra.cwiseAbs().maxCoeff()});
    nf.iter = max_iters;
    nf.dx = last_dx_norm;
    nf.row_dx = worst_dx_row;
    nf.res = last_res_norm;
    nf.row_res = worst_res_row;
    nf.x_scale = x_scale;
    nf.rhs_scale = rhs_scale;
    nf.tol_dx = tol_dx;
    nf.tol_res = tol_res;
    report(nf);
}

/// By-value form of `solve_with_newton_in_place`: `x_init` is left
/// untouched when the solve throws (or reports to `fail`).
[[nodiscard]] inline Vector solve_with_newton_b_extra(
    const PwlSegment& seg,
    const NonlinearRefreshFn& refresh,
    const topology::Graph& graph,
    const DevicePool& pool,
    const Vector& x_init,
    const Vector& b_extra,
    Size max_iters = Size{50},
    Real tol_dx  = Real{1e-9},
    Real tol_res = Real{1e-9},
    bool enable_line_search = false,
    bool enable_lm = false,
    NewtonWorkspace* ws = nullptr,
    NewtonRoundoffAcceptance* roundoff = nullptr,
    NewtonFailure* fail = nullptr) {
    Vector x = x_init;
    solve_with_newton_in_place(seg, refresh, graph, pool, x, b_extra,
                               max_iters, tol_dx, tol_res,
                               enable_line_search, enable_lm, ws, roundoff, fail);
    return x;
}

/// Layer 4 V3 entry point — Newton without trap-companion
/// history (b_extra = 0). Delegates to the b_extra overload.
[[nodiscard]] inline Vector solve_with_newton(
    const PwlSegment& seg,
    const NonlinearRefreshFn& refresh,
    const topology::Graph& graph,
    const DevicePool& pool,
    const Vector& x_init,
    Size max_iters = Size{50},
    Real tol_dx  = Real{1e-9},
    Real tol_res = Real{1e-9}) {
    const Vector zero_b_extra =
        Vector::Zero(static_cast<Index>(seg.state_size));
    return solve_with_newton_b_extra(
        seg, refresh, graph, pool, x_init, zero_b_extra,
        max_iters, tol_dx, tol_res);
}

/// Convenience: no-op refresh function for linear-only systems.
/// Useful for testing the Newton path with a circuit that has
/// no Nonlinear-kind branches (the loop should converge in 1
/// iteration).
[[nodiscard]] inline Real noop_refresh(
    const Vector& /*x*/, sparse::Matrix& J_nl, Vector& f_nl,
    const topology::Graph& /*graph*/,
    const DevicePool& /*pool*/) {
    if (J_nl.rows() > 0) {
        J_nl.setZero();
    }
    if (f_nl.size() > 0) {
        f_nl.setZero();
    }
    return Real{0};
}

}  // namespace pulsim::pwl
