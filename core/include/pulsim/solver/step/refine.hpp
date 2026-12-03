#pragma once

// One step of iterative refinement of J·x = b on J's own LU factor, kept only
// when it lowers the solution's componentwise backward error
//     omega(x) = max_i |b - J·x|_i / (|J|·|x| + |b|)_i
// (Oettli-Prager; LAPACK's BERR). The row-scaled measure is the one that can
// see the defect it repairs: at a probe-sized step an inductor row carries
// 2L/h (1e12 at 2e-15 s) and its own residual is that row's double rounding,
// larger than the node-row KCL error the refinement removes, so an unscaled
// norm would decide at round-off.

#include "pulsim/numeric/types.hpp"
#include "pulsim/sparse/solver.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace pulsim::step {

enum class Refined : int { NotTried = 0, Applied = 1, Rejected = -1 };

/// Buffers of one refinement, held by the caller across solves: sized once,
/// then no allocation per call.
struct RefineWork {
    Vector r, s, dx, x1;
};

/// omega(x); r = b - J·x on return. One pass over J's entries (|J| is never
/// formed). The sums run in the order Eigen evaluates the expressions they
/// replace: `b - J * x` as r = b, then r -= J(:,k)·x_k column by column;
/// `J.cwiseAbs() * x.cwiseAbs() + b.cwiseAbs()` as the product, then + |b|.
/// So a refined solve keeps its bits.
[[nodiscard]] inline Real backward_error(const sparse::Matrix& J, const Vector& b,
                                         const Vector& x, Vector& r, Vector& s) {
    r = b;
    s.setZero(b.size());
    for (Index k = 0; k < J.outerSize(); ++k) {
        const Real xk = x[k];
        const Real ak = std::abs(xk);
        for (sparse::Matrix::InnerIterator it(J, k); it; ++it) {
            r[it.row()] -= it.value() * xk;
            s[it.row()] += std::abs(it.value()) * ak;
        }
    }
    s += b.cwiseAbs();
    // a row with (almost) nothing in it is judged against eps of the largest
    // row, not its own 1e-25 (an idle node would read omega = 1 otherwise)
    const Real s_floor = (s.size() > 0 ? s.maxCoeff() : Real{0})
                         * std::numeric_limits<Real>::epsilon();
    Real w = 0;
    for (Index i = 0; i < r.size(); ++i) {
        const Real a = std::abs(r[i]);
        if (a == 0) continue;
        const Real d = std::max(s[i], s_floor);
        if (!(d > 0)) return std::numeric_limits<Real>::infinity();
        w = std::max(w, a / d);
    }
    return w;
}

[[nodiscard]] inline Real backward_error(const sparse::Matrix& J, const Vector& b,
                                         const Vector& x, Vector& r) {
    Vector s;
    return backward_error(J, b, x, r, s);
}

/// A solve whose omega is at most this is at its own rounding (a row of a
/// few terms sums to within a few eps): it is not refined, so a run that never
/// lost a pivot keeps its bits. The pivot loss reads 1e-8..1e-5 (2026-12-01).
inline constexpr Real kRefineOmegaFloor = 64 * std::numeric_limits<Real>::epsilon();

/// The floor of a conductance-form run's refinement (TrBdf2Options::
/// refine_probe_solves): a node row's omega is its KCL error relative to the
/// currents it sums, and 1e-9 is the level the 2026-12 survey called a loss
/// ("more than 1e-9 of the peak current"), four decades under the default rtol
/// of 1e-5. Below it the refinement changed no accuracy reading beyond the
/// exact engine's own floor and, refining
/// down to 64 eps, cost up to +36 % wall time on circuits whose every solve is
/// probe-sized (synchronous flyback: 45 % of its 65k checks between 64 eps and
/// 1e-9, 0.4 % above; 2026-12-03).
inline constexpr Real kRefineOmegaLoss = 1e-9;

/// `f` must hold a factor of `J` (any backend). `x` is replaced only when
/// omega(x) is above `floor` and the refined solution is finite with a
/// strictly smaller omega.
inline Refined refine_once_checked(const sparse::Matrix& J, const Vector& b,
                                   const sparse::DirectSolver& f, Vector& x,
                                   RefineWork& w, Real floor = kRefineOmegaFloor) {
    const Real w0 = backward_error(J, b, x, w.r, w.s);
    if (!(w0 > floor)) return Refined::NotTried;
    w.dx.resize(x.size());
    f.solve(w.r, w.dx);
    if (!w.dx.allFinite()) return Refined::Rejected;
    w.x1 = x + w.dx;
    if (!(backward_error(J, b, w.x1, w.r, w.s) < w0)) return Refined::Rejected;
    x.swap(w.x1);
    return Refined::Applied;
}

inline Refined refine_once_checked(const sparse::Matrix& J, const Vector& b,
                                   const sparse::DirectSolver& f, Vector& x) {
    RefineWork w;
    return refine_once_checked(J, b, f, x, w);
}

}  // namespace pulsim::step
