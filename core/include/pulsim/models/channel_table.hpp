#pragma once

// =============================================================================
// Pulsim — tabulated MOSFET channel I_D(V_GS, V_DS) (add-power-mosfet-
// datasheet-device task 5.1)
// =============================================================================
//
// A rectilinear grid V_GS[i] × V_DS[j] (V_DS[0] = 0) of drain currents
// I[i][j] ≥ 0, non-decreasing in both arguments, with the V_DS = 0 column
// identically zero (no current without a voltage).
//
// The law (x = V_GS, y = V_DS ≥ 0), C¹ everywhere, exact at every node, and
// non-decreasing in x and in y on the whole plane (so passive, below):
//  * each row a is a cubic Hermite g_a(y) (linear past the last V_DS point
//    at its end tangent); tangents d[a][j] are the Fritsch–Butland ones,
//    clipped to [0, 1.5·min(adjacent secants)] (each end of a cell takes at
//    most half of its rise), then lowered (min-plus closure along each
//    V_DS column) until adjacent rows are ordered coefficient by coefficient
//    in the Bernstein form of every cell (|d[a+1][j] − d[a][j]| bounded by
//    the row gap over h/3; past the grid d[a][last] ≤ d[a+1][last]).
//  * between rows a cubic Hermite in x whose tangent at row a is a fixed
//    linear combination of rows, m_a(y) = w0·g_{a−1} + w1·g_a + w2·g_{a+1}:
//    the three-point slope s·(λ δ⁺ + ρ δ⁻) inside, s·δ⁻ on the top row, κ·g_0
//    on the lowest row, with the scalars s ∈ [0, 1], κ ≥ 0 the largest that
//    keep the cell's 4×4 Bernstein net non-decreasing along both axes (a
//    ratio test on linear inequalities; each tangent takes at most half of
//    the row gap). A tensor Bernstein patch with a monotone net is monotone.
//  * below the lowest row I = σ(x)·g_0(y): σ the cubic from (V_off, 0, slope
//    0) to (V_GS[0], 1, slope κ), 0 below V_off. A datasheet output curve set
//    says nothing below its first curve; the channel goes to cutoff there.
//    V_off: the square law through the two lowest rows at the last V_DS
//    point (√I linear in V_GS), not below 0 V for a V_GS[0] > 0, one row
//    spacing below V_GS[0] when neither applies; κ = min(2/(V_GS[0] − V_off),
//    the ratio-test bound). An all-zero lowest row gives I = 0 below it.
//  * above the top row I = g_top + τ(1 − e^{−u/τ})·m_top, τ = h_top/3 (the
//    transconductance fades instead of growing linearly).
// Proof of passivity: I(x, 0) = 0 and ∂I/∂y ≥ 0 give I ≥ 0 for y ≥ 0; the
// swap below gives i ≤ 0 for V_DS < 0, so i·V_DS ≥ 0; ∂i/∂V_DS is ∂I/∂y ≥ 0
// for V_DS ≥ 0 and ∂I/∂x + ∂I/∂y ≥ 0 for V_DS < 0.
//
// Third quadrant by terminal swap: with V_DS < 0 the drain is the source,
//     i(V_GS, V_DS) = −I(V_GS − V_DS, −V_DS),
// C¹ at V_DS = 0 because the V_DS = 0 column is zero (so is its V_GS
// tangent): both sides give i = 0, ∂i/∂V_GS = 0, ∂i/∂V_DS = I_d(V_GS, 0).
//
// Refusals (pulsim::NetlistError, Python `pulsim.NetlistError`) name the
// offending axis point.

#include "pulsim/numeric/types.hpp"
#include "pulsim/sim/error.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <limits>
#include <string>
#include <vector>

namespace pulsim::models {

class ChannelTable {
public:
    /// The current and its two partials at one bias point.
    struct Eval {
        Real i = 0, di_dvgs = 0, di_dvds = 0;
    };

    /// `I[i][j]` = I_D at (v_gs[i], v_ds[j]) [A].
    ChannelTable(std::vector<Real> v_gs, std::vector<Real> v_ds,
                 std::vector<std::vector<Real>> I)
        : x_(std::move(v_gs)), y_(std::move(v_ds)), f_(std::move(I)) {
        validate_();
        build_();
    }

    [[nodiscard]] const std::vector<Real>& v_gs() const noexcept { return x_; }
    [[nodiscard]] const std::vector<Real>& v_ds() const noexcept { return y_; }
    [[nodiscard]] const std::vector<std::vector<Real>>& current_grid() const noexcept { return f_; }
    /// V_GS at and below which the channel is off (the continuation below
    /// the lowest row); the lowest row itself when that row is all zero.
    [[nodiscard]] Real v_off() const noexcept { return x_.front() - z_; }

    /// The first-quadrant law I(V_GS, V_DS) for V_DS ≥ 0 (also evaluated,
    /// by its continuation, below 0 — `current` never does that).
    [[nodiscard]] Eval forward(Real vgs, Real vds) const noexcept {
        const std::size_t nx = x_.size(), ny = y_.size();
        // rows at y: the cubic of cell j, or the line past the last point
        const bool ext = vds > y_.back();
        const std::size_t j = ext ? ny - 2 : cell_(y_, vds);
        const Real hy = y_[j + 1] - y_[j], u = (vds - y_[j]) / hy;
        Real bu[4], dbu[4];
        hermite_(u, bu, dbu);
        auto row = [&](std::size_t a) -> GY {
            if (ext) {
                return {f_[a][ny - 1] + (vds - y_[ny - 1]) * d_[a][ny - 1], d_[a][ny - 1]};
            }
            const Real f0 = f_[a][j], f1 = f_[a][j + 1], d0 = d_[a][j], d1 = d_[a][j + 1];
            return {bu[0] * f0 + bu[1] * f1 + hy * (bu[2] * d0 + bu[3] * d1),
                    (dbu[0] * f0 + dbu[1] * f1) / hy + dbu[2] * d0 + dbu[3] * d1};
        };
        // the x-tangent of row a: a fixed combination of rows a−1, a, a+1
        auto xtan = [&](std::size_t a) -> GY {
            GY m{0, 0};
            for (std::size_t k = 0; k < 3; ++k) {
                const Real w = w_[a][k];
                if (w == Real{0}) continue;
                const GY r = row(a + k - 1);
                m.g += w * r.g;
                m.gy += w * r.gy;
            }
            return m;
        };
        if (vgs < x_.front()) {               // toward cutoff below the lowest row
            if (f_[0][ny - 1] == Real{0}) return {};
            const Real s = (vgs - v_off()) / z_;
            if (!(s > Real{0})) return {};
            const Real zk = z_ * kappa_;
            const Real sig = s * s * (Real{3} - Real{2} * s) + (s * s * s - s * s) * zk;
            const Real dsig = (Real{6} * s * (Real{1} - s) + (Real{3} * s * s - Real{2} * s) * zk) / z_;
            const GY g0 = row(0);
            return {sig * g0.g, dsig * g0.g, sig * g0.gy};
        }
        if (vgs > x_.back()) {                // the transconductance fades above the top row
            const Real tau = (x_[nx - 1] - x_[nx - 2]) / Real{3};
            const Real q = -(vgs - x_.back()) / tau;
            const Real c = -tau * std::expm1(q), e = std::exp(q);
            const GY g = row(nx - 1), m = xtan(nx - 1);
            return {g.g + c * m.g, e * m.g, g.gy + c * m.gy};
        }
        const std::size_t i = cell_(x_, vgs);
        const Real hx = x_[i + 1] - x_[i], t = (vgs - x_[i]) / hx;
        Real bt[4], dbt[4];
        hermite_(t, bt, dbt);
        const GY g0 = row(i), g1 = row(i + 1), m0 = xtan(i), m1 = xtan(i + 1);
        return {bt[0] * g0.g + bt[1] * g1.g + hx * (bt[2] * m0.g + bt[3] * m1.g),
                (dbt[0] * g0.g + dbt[1] * g1.g) / hx + dbt[2] * m0.g + dbt[3] * m1.g,
                bt[0] * g0.gy + bt[1] * g1.gy + hx * (bt[2] * m0.gy + bt[3] * m1.gy)};
    }
    /// The terminal-swap branch: −I(V_GS − V_DS, −V_DS) and its partials.
    [[nodiscard]] Eval reverse(Real vgs, Real vds) const noexcept {
        const Eval e = forward(vgs - vds, -vds);
        return {-e.i, -e.di_dvgs, e.di_dvgs + e.di_dvds};
    }
    /// The drain current at (V_GS, V_DS), either sign of V_DS.
    [[nodiscard]] Eval current(Real vgs, Real vds) const noexcept {
        return vds >= Real{0} ? forward(vgs, vds) : reverse(vgs, vds);
    }

private:
    std::vector<Real> x_, y_;
    std::vector<std::vector<Real>> f_, d_;        // values, V_DS tangents
    std::vector<std::array<Real, 3>> w_;          // x-tangent of row a on rows a−1, a, a+1
    Real kappa_ = 0, z_ = 0;                      // below the lowest row

    struct GY { Real g, gy; };                    // a value and its V_DS derivative
    using Vec = std::vector<Real>;

    [[noreturn]] static void refuse_(const std::string& why) {
        throw NetlistError("ChannelTable", "", "ChannelTable: " + why);
    }

    void validate_() const {
        auto axis = [](const std::vector<Real>& a, const char* nm) {
            if (a.size() < 2) {
                refuse_(std::format("the {} axis needs at least 2 points (got {})", nm, a.size()));
            }
            for (std::size_t k = 0; k < a.size(); ++k) {
                if (!std::isfinite(a[k]) || (k > 0 && !(a[k] > a[k - 1]))) {
                    refuse_(std::format("the {} axis must be finite and strictly increasing; "
                                        "point {} = {}{}", nm, k, a[k],
                                        k > 0 ? std::format(" follows {}", a[k - 1]) : ""));
                }
            }
        };
        axis(x_, "V_GS");
        axis(y_, "V_DS");
        if (y_.front() != Real{0}) {
            refuse_(std::format("the V_DS axis must start at 0 (got {}): the third "
                                "quadrant is the terminal swap of the first", y_.front()));
        }
        if (f_.size() != x_.size()) {
            refuse_(std::format("{} rows of current for {} V_GS points", f_.size(), x_.size()));
        }
        for (std::size_t i = 0; i < x_.size(); ++i) {
            if (f_[i].size() != y_.size()) {
                refuse_(std::format("row V_GS = {} has {} currents for {} V_DS points",
                                    x_[i], f_[i].size(), y_.size()));
            }
            for (std::size_t j = 0; j < y_.size(); ++j) {
                const Real v = f_[i][j];
                if (!std::isfinite(v)) {
                    refuse_(std::format("I_D(V_GS = {}, V_DS = {}) = {} is not finite", x_[i], y_[j], v));
                }
                if (j == 0 && v != Real{0}) {
                    refuse_(std::format("I_D(V_GS = {}, V_DS = 0) = {} must be 0 (no current "
                                        "without a drain voltage)", x_[i], v));
                }
                if (j > 0 && v < f_[i][j - 1]) {
                    refuse_(std::format("not monotone in V_DS at V_GS = {}: I_D(V_DS = {}) = {} is "
                                        "below I_D(V_DS = {}) = {} (point [{}][{}])",
                                        x_[i], y_[j], v, y_[j - 1], f_[i][j - 1], i, j));
                }
                if (i > 0 && v < f_[i - 1][j]) {
                    refuse_(std::format("not monotone in V_GS at V_DS = {}: I_D(V_GS = {}) = {} is "
                                        "below I_D(V_GS = {}) = {} (point [{}][{}])",
                                        y_[j], x_[i], v, x_[i - 1], f_[i - 1][j], i, j));
                }
            }
        }
    }

    /// Monotone (Fritsch–Butland) tangents of samples `v` on knots `t`.
    static std::vector<Real> pchip_(const std::vector<Real>& t, const std::vector<Real>& v) {
        const std::size_t n = t.size();
        std::vector<Real> d(n, Real{0}), s(n - 1);
        for (std::size_t k = 0; k + 1 < n; ++k) s[k] = (v[k + 1] - v[k]) / (t[k + 1] - t[k]);
        if (n == 2) { d[0] = d[1] = s[0]; return d; }
        for (std::size_t k = 1; k + 1 < n; ++k) {
            if (s[k - 1] * s[k] > Real{0}) {
                const Real h0 = t[k] - t[k - 1], h1 = t[k + 1] - t[k];
                const Real w1 = Real{2} * h1 + h0, w2 = h1 + Real{2} * h0;
                d[k] = (w1 + w2) / (w1 / s[k - 1] + w2 / s[k]);
            }
        }
        auto end = [](Real h0, Real h1, Real s0, Real s1) {
            Real e = ((Real{2} * h0 + h1) * s0 - h0 * s1) / (h0 + h1);
            if (e * s0 <= Real{0}) e = Real{0};
            else if (s0 * s1 <= Real{0} && std::abs(e) > std::abs(Real{3} * s0)) e = Real{3} * s0;
            return e;
        };
        d[0] = end(t[1] - t[0], t[2] - t[1], s[0], s[1]);
        d[n - 1] = end(t[n - 1] - t[n - 2], t[n - 2] - t[n - 3], s[n - 2], s[n - 3]);
        return d;
    }

    /// Largest s in [0, s_hi] with a[k] + s·b[k] ≥ 0 for every k (a ≥ 0 up to round-off).
    static Real limit_(const Vec& a, const Vec& b, Real s_hi) noexcept {
        for (std::size_t k = 0; k < a.size(); ++k) {
            if (b[k] < Real{0}) s_hi = std::min(s_hi, std::max(a[k], Real{0}) / -b[k]);
        }
        return s_hi;
    }
    static Vec mul_(Real p, Vec v) {
        for (Real& e : v) e *= p;
        return v;
    }
    static Vec lin_(Real p, const Vec& a, Real q, const Vec& b) {
        Vec r(a.size());
        for (std::size_t k = 0; k < a.size(); ++k) r[k] = p * a[k] + q * b[k];
        return r;
    }
    /// Steps along V_DS of a Bernstein vector: three per cell, then the slope past the grid.
    static Vec steps_(const Vec& v) {
        Vec r;
        const std::size_t cells = (v.size() - 2) / 4;
        for (std::size_t j = 0; j < cells; ++j) {
            for (std::size_t l = 0; l < 3; ++l) r.push_back(v[4 * j + l + 1] - v[4 * j + l]);
        }
        r.push_back(v.back());
        return r;
    }

    void build_() {
        const std::size_t nx = x_.size(), ny = y_.size();
        // V_DS tangents: Fritsch–Butland, each cell end taking at most half the rise
        d_.resize(nx);
        for (std::size_t a = 0; a < nx; ++a) {
            d_[a] = pchip_(y_, f_[a]);
            for (std::size_t j = 0; j < ny; ++j) {
                Real cap = std::numeric_limits<Real>::infinity();
                if (j > 0) cap = (f_[a][j] - f_[a][j - 1]) / (y_[j] - y_[j - 1]);
                if (j + 1 < ny) cap = std::min(cap, (f_[a][j + 1] - f_[a][j]) / (y_[j + 1] - y_[j]));
                d_[a][j] = std::clamp(d_[a][j], Real{0}, Real{1.5} * cap);
            }
        }
        // rows ordered in every Bernstein coefficient: lower each column to the
        // largest tangents with d[a+1] − d[a] ≤ gap / Y_left, d[a] − d[a+1] ≤ gap / Y_right
        // (past the grid: d[a] ≤ d[a+1]); a forward and a backward min-plus pass
        for (std::size_t j = 0; j < ny; ++j) {
            auto gap = [&](std::size_t a) { return f_[a + 1][j] - f_[a][j]; };
            for (std::size_t a = 0; a + 1 < nx; ++a) {
                if (j > 0) {
                    d_[a + 1][j] = std::min(d_[a + 1][j], d_[a][j] + gap(a) * Real{3} / (y_[j] - y_[j - 1]));
                }
            }
            for (std::size_t a = nx - 1; a-- > 0;) {
                const Real up = j + 1 < ny ? gap(a) * Real{3} / (y_[j + 1] - y_[j]) : Real{0};
                d_[a][j] = std::min(d_[a][j], d_[a + 1][j] + up);
            }
        }
        // Bernstein vectors of the rows: 4 per V_DS cell, then (value, slope) past the grid
        std::vector<Vec> B(nx);
        for (std::size_t a = 0; a < nx; ++a) {
            for (std::size_t j = 0; j + 1 < ny; ++j) {
                const Real Y = (y_[j + 1] - y_[j]) / Real{3};
                B[a].insert(B[a].end(), {f_[a][j], f_[a][j] + Y * d_[a][j],
                                         f_[a][j + 1] - Y * d_[a][j + 1], f_[a][j + 1]});
            }
            B[a].push_back(f_[a][ny - 1]);
            B[a].push_back(d_[a][ny - 1]);
        }
        // x-tangents m_a = s·(target), s the largest keeping every 4×4 net monotone:
        // net along x: B_a, B_a + X m_a, B_{a+1} − X m_{a+1}, B_{a+1} (X = h/3); each
        // tangent takes at most half of the gap, and the inner rows must rise along V_DS
        w_.assign(nx, {Real{0}, Real{0}, Real{0}});
        auto X = [&](std::size_t a) { return (x_[a + 1] - x_[a]) / Real{3}; };
        auto rise = [&](std::size_t a, std::size_t b) { return lin_(Real{0.5}, B[b], Real{-0.5}, B[a]); };
        for (std::size_t a = 1; a < nx; ++a) {
            const bool top = a + 1 == nx;
            const Real hl = x_[a] - x_[a - 1], hr = top ? Real{0} : x_[a + 1] - x_[a];
            const Real Xl = X(a - 1), Xr = top ? Xl : X(a);   // top: τ of the fade above
            const Vec dn = mul_(Real{1} / hl, lin_(Real{1}, B[a], Real{-1}, B[a - 1]));
            const Vec up = top ? Vec(dn.size(), Real{0})
                               : mul_(Real{1} / hr, lin_(Real{1}, B[a + 1], Real{-1}, B[a]));
            // m = s·(λ·δ⁺ + ρ·δ⁻): the largest s ≤ 1 for one (λ, ρ)
            auto scale = [&](Real lam, Real rho) {
                const Vec m = lin_(lam, up, rho, dn), sa = steps_(B[a]), sm = steps_(m);
                Real s = limit_(sa, mul_(Xr, sm), Real{1});              // rises: net row 1 above / fade
                s = limit_(sa, mul_(-Xl, sm), s);                         // rises: net row 2 below
                s = limit_(rise(a - 1, a), mul_(-Xl, m), s);              // half the gap below
                return top ? s : limit_(rise(a, a + 1), mul_(-Xr, m), s); // half the gap above
            };
            // from the three-point slope toward the backward difference (lower rows
            // saturate first, so δ⁻ keeps the tangent flat where row a is flat): the
            // first weight that needs no scaling, else the one that needs the least
            const Real lam0 = top ? Real{0} : hl / (hl + hr);
            Real lam = lam0, rho = Real{1} - lam0, s = Real{-1};
            for (int k = 0; k <= 4; ++k) {
                const Real th = Real(k) / Real{4}, l = (Real{1} - th) * lam0, r = Real{1} - l;
                const Real sk = scale(l, r);
                if (sk > s) { s = sk; lam = l; rho = r; }
                if (s >= Real{1}) break;
            }
            w_[a] = {-s * rho / hl, s * (rho / hl - (top ? Real{0} : lam / hr)), top ? Real{0} : s * lam / hr};
        }
        // the lowest row: m_0 = κ·g_0 (so the continuation below is σ(x)·g_0), cutoff at V_off
        const Real h0 = x_[1] - x_[0], i0 = f_[0][ny - 1], i1 = f_[1][ny - 1];
        if (i0 == Real{0}) return;                                    // z_ = 0: off below the row
        z_ = std::sqrt(i1) > std::sqrt(i0)
                 ? h0 * std::sqrt(i0) / (std::sqrt(i1) - std::sqrt(i0))   // √I linear in V_GS
                 : std::numeric_limits<Real>::infinity();
        if (x_[0] > Real{0}) z_ = std::min(z_, x_[0]);                // off at V_GS ≤ 0
        if (!std::isfinite(z_)) z_ = h0;
        kappa_ = limit_(rise(0, 1), mul_(-X(0), B[0]), Real{2} / z_);
        w_[0] = {Real{0}, kappa_, Real{0}};
    }

    static std::size_t cell_(const std::vector<Real>& a, Real v) noexcept {
        const auto it = std::upper_bound(a.begin(), a.end(), v);
        const auto j = static_cast<std::size_t>(it - a.begin());
        return std::min(j == 0 ? std::size_t{0} : j - 1, a.size() - 2);
    }

    /// Cubic Hermite basis on [0, 1]: H0, H1 (end values), G0, G1 (end tangents), and d/ds.
    static void hermite_(Real s, Real b[4], Real db[4]) noexcept {
        const Real s2 = s * s, s3 = s2 * s;
        b[0] = Real{2} * s3 - Real{3} * s2 + Real{1};
        b[1] = Real{3} * s2 - Real{2} * s3;
        b[2] = s3 - Real{2} * s2 + s;
        b[3] = s3 - s2;
        db[0] = Real{6} * s2 - Real{6} * s;
        db[1] = Real{6} * s - Real{6} * s2;
        db[2] = Real{3} * s2 - Real{4} * s + Real{1};
        db[3] = Real{3} * s2 - Real{2} * s;
    }
};

}  // namespace pulsim::models
