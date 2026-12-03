// refactor-unified-transient-stepper task 5.2: the fixed engine's policies.
#include <catch2/catch_test_macros.hpp>

#include "pulsim/solver/step/policies.hpp"

namespace step = pulsim::step;

TEST_CASE("HalvingLadder: 2^h sub-steps of dt / 2^h, cap clamped at 20", "[step]") {
    STATIC_CHECK(step::HalvingLadder::cap(3) == 3);
    STATIC_CHECK(step::HalvingLadder::cap(1000) == 20);
    STATIC_CHECK(step::HalvingLadder::n_sub(4) == 16);
    CHECK(step::HalvingLadder::sub_dt(1e-6, 2) == 1e-6 / 4.0);
}

TEST_CASE("GuardPolicy: freeze, then clamp; 0 turns each off", "[step]") {
    auto r = step::GuardPolicy::apply(1.0, 500.0, 0.0, 0.0);
    CHECK((r.i == 500.0 && !r.froze && !r.clamped));
    r = step::GuardPolicy::apply(1.0, 500.0, 100.0, 0.0);
    CHECK((r.i == 1.0 && r.froze && !r.clamped));
    r = step::GuardPolicy::apply(1.0, 50.0, 100.0, 20.0);
    CHECK((r.i == 20.0 && !r.froze && r.clamped));
    r = step::GuardPolicy::apply(-30.0, -60.0, 100.0, 20.0);
    CHECK((r.i == -20.0 && !r.froze && r.clamped));
    // the freeze restores the pre-step current, which the clamp still bounds
    r = step::GuardPolicy::apply(-30.0, 500.0, 100.0, 20.0);
    CHECK((r.i == -20.0 && r.froze && r.clamped));
}

// fix/core-tiny-step-refinement: one refinement step, kept only when it lowers
// the componentwise backward error.
#include "pulsim/solver/step/refine.hpp"

namespace {
pulsim::sparse::Matrix dense_to_sparse(std::initializer_list<std::initializer_list<double>> rows) {
    const auto n = static_cast<pulsim::Index>(rows.size());
    pulsim::sparse::Matrix M(n, n);
    pulsim::Index i = 0;
    for (const auto& row : rows) {
        pulsim::Index j = 0;
        for (double v : row) { if (v != 0) M.insert(i, j) = v; ++j; }
        ++i;
    }
    M.makeCompressed();
    return M;
}
}  // namespace

TEST_CASE("refine_once_checked: kept when it lowers the backward error, else x untouched", "[step]") {
    using pulsim::Vector;
    // A node (0.1 S to ground, an inductor current leaving it) and the inductor's
    // trapezoidal row at 2L/h = 1e12: partial pivoting takes the inductor row as
    // the node column's pivot (|1| > 0.1), so KCL comes back from 1e12-sized terms.
    const auto J = dense_to_sparse({{0.1, 1.0, 0.0}, {1.0, -1e12, -1.0}, {0.0, 1.0, -0.05}});
    const Vector x_true = (Vector(3) << 3.7, 0.59, 2.3).finished();
    const Vector b = J * x_true;
    auto f = pulsim::sparse::make_default_solver();
    REQUIRE(f->analyze(J));
    REQUIRE(f->factorize(J));
    Vector x(3), r;
    f->solve(b, x);
    const double w0 = step::backward_error(J, b, x, r);
    Vector xr = x;
    const auto res = step::refine_once_checked(J, b, *f, xr);
    const double w1 = step::backward_error(J, b, xr, r);
    INFO("omega before " << w0 << " after " << w1);
    if (w0 > step::kRefineOmegaFloor) {   // the pivot was lost (column order: backend)
        CHECK(res == step::Refined::Applied);
        CHECK(w1 < w0);
    }

    // a no-op: an exact solution has omega 0, at its rounding -> not tried, bits kept
    const auto D = dense_to_sparse({{2.0, 0.0}, {0.0, 4.0}});
    const Vector bd = (Vector(2) << 1.0, 1.0).finished();
    auto fd = pulsim::sparse::make_default_solver();
    REQUIRE(fd->analyze(D));
    REQUIRE(fd->factorize(D));
    Vector xd = (Vector(2) << 0.5, 0.25).finished();
    CHECK(step::refine_once_checked(D, bd, *fd, xd) == step::Refined::NotTried);
    CHECK((xd[0] == 0.5 && xd[1] == 0.25));

    // a step that makes things worse: the factor of -J turns the correction
    // around, doubling the error; it is rejected and x is left as it was
    pulsim::sparse::Matrix Jn = -J;
    auto fn = pulsim::sparse::make_default_solver();
    REQUIRE(fn->analyze(Jn));
    REQUIRE(fn->factorize(Jn));
    Vector xw = x_true;
    xw[0] += 1e-3;   // a visibly wrong start, omega ~ 1e-4 on the node row
    const Vector xw0 = xw;
    CHECK(step::refine_once_checked(J, b, *fn, xw) == step::Refined::Rejected);
    CHECK(xw == xw0);
    // the same start on the right factor: applied, and the error shrinks
    CHECK(step::refine_once_checked(J, b, *f, xw) == step::Refined::Applied);
    CHECK(std::abs(xw[0] - x_true[0]) < 1e-6);

    // the caller-held workspace gives the same bits as the one-shot call, and
    // a floor above the start's omega leaves x untouched (kRefineOmegaLoss, the
    // floor of a conductance-form run with refine_probe_solves)
    step::RefineWork work;
    Vector xa = x_true, xb = x_true;
    xa[0] += 1e-3;
    xb[0] += 1e-3;
    const auto ra = step::refine_once_checked(J, b, *f, xa);
    const auto rb = step::refine_once_checked(J, b, *f, xb, work);
    CHECK(ra == rb);
    CHECK(xa == xb);
    Vector xc = x_true;
    xc[0] += 1e-12;   // omega ~ 1e-13 on the node row: under 1e-9
    Vector rr;
    const double wc = step::backward_error(J, b, xc, rr);
    REQUIRE(wc > step::kRefineOmegaFloor);
    REQUIRE(wc < step::kRefineOmegaLoss);
    const Vector xc0 = xc;
    CHECK(step::refine_once_checked(J, b, *f, xc, work, step::kRefineOmegaLoss)
          == step::Refined::NotTried);
    CHECK(xc == xc0);
}
