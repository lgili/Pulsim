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

[[nodiscard]] inline Real backward_error(const sparse::Matrix& J, const Vector& b,
                                         const Vector& x, Vector& r) {
    r = b - J * x;
    const Vector s = J.cwiseAbs() * x.cwiseAbs() + b.cwiseAbs();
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

/// A solve whose omega is at most this is at its own rounding (a row of a
/// few terms sums to within a few eps): it is not refined, so a run that never
/// lost a pivot keeps its bits. The pivot loss reads 1e-8..1e-5 (2026-12-01).
inline constexpr Real kRefineOmegaFloor = 64 * std::numeric_limits<Real>::epsilon();

/// `f` must hold a factor of `J` (any backend). `x` is replaced only when
/// omega(x) is above kRefineOmegaFloor and the refined solution is finite
/// with a strictly smaller omega.
inline Refined refine_once_checked(const sparse::Matrix& J, const Vector& b,
                                   const sparse::DirectSolver& f, Vector& x) {
    Vector r;
    const Real w0 = backward_error(J, b, x, r);
    if (!(w0 > kRefineOmegaFloor)) return Refined::NotTried;
    Vector dx(x.size());
    f.solve(r, dx);
    if (!dx.allFinite()) return Refined::Rejected;
    Vector x1 = x + dx;
    if (!(backward_error(J, b, x1, r) < w0)) return Refined::Rejected;
    x = std::move(x1);
    return Refined::Applied;
}

}  // namespace pulsim::step
