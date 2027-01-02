#pragma once

// =============================================================================
// Pulsim — the exact engine's segment integrals for recorders (release finding
// F-B2-1, openspec/changes/update-number-changing-release/fixes/
// exact-buck-integrals.md)
// =============================================================================
//
// Between two events the exact engine's state is its mode's closed form. In
// the augmented energy coordinates of period_integrals.hpp (x̄ = (x, 1),
// x̃ = d∘x̄, As = d·[[A, b], [0, 0]]·d⁻¹ = V·diag(μ)·V⁻¹, z = V⁻¹ x̃0) a probe
// that is a polynomial of degree ≤ 2 in its readings, each reading affine in
// the state (v(), i() of a state column, a resistor, a PWL switch or diode
// under the step's mask, a constant current source) or the product of two
// (p()), is a quadratic form of x̄:
//
//   degree ≤ 1   y(s) = l·x̄(s) = Σ_i α_i e^{μ_i s},           α = r ∘ ζ,  r = Vᵀ(l/d)
//   degree 2     y(s) = x̄ᵀQx̄ = Σ_ij β_ij e^{(μ_i+μ_j) s},     β_ij = B_ij ζ_i ζ_j,  B = Vᵀ(D⁻¹QD⁻¹)V
//
// with ζ = z ∘ e^{μ s0} the modal coordinates at the piece's start s0. Over
// [s0, s0 + L], with the ONE kernel of period_integrals.hpp
// (detail::phi1_kernel / phi1_pair_kernel: ∫₀ᴸ e^{νs} ds = L·φ₁(νL)):
//
//   ∫y  = Σ_i α_i Lφ₁(μ_i L)                   ∫y² = Σ_ij α_i α_j Lφ₁((μ_i+μ_j)L)
//   ∫y  = Σ_ij β_ij Lφ₁((μ_i+μ_j)L)            ∫y² = Σ_pq γ_p γ_q Lφ₁((σ_p+σ_q)L)
//
// (degree 2: p, q run over the pairs i ≤ j, σ_p = μ_i + μ_j, γ_p = β_ii or
// 2β_ij). No quadrature and no output grid: the integrals are the
// trajectory's. A zero eigenvalue (the augmented constant, an integrator)
// gives φ₁(0) = 1 exactly; φ₁ keeps relative error near u at every argument
// (expm1 form), so |μL| = 1e-12 loses nothing to cancellation.
//
// Conditioning. A modal sum over products of p modal expansions carries
// u·κ₂(Ṽ)^p·Σ|terms| (measured on a near-defective pair, δ/a = 1e-3: ∫y
// 6e-13, ∫y² 8e-10, a degree-2 ∫y² 6e-6): p = 1 for the state, 2 for a
// degree-1 ∫y² and a degree-2 ∫y, 4 for a degree-2 ∫y². Each is taken modal
// only under the propagator's bar, u·κ^p ≤ 1e-10. Otherwise (a near-
// defective pair: critical damping, a degenerate cluster of paralleled
// banks) the matrix form, with no eigenvectors:
//
//   Φ = e^{As L},  I = ∫₀ᴸ Φ ds,  W_Q = ∫₀ᴸ Φᵀ Q Φ ds
//   (Taylor at h = L/2^k with ‖As‖₁,∞ h ≤ 1/4, then k doublings
//    Φ(2h) = Φ(h)², I(2h) = I(h) + Φ(h)I(h), W(2h) = W(h) + Φ(h)ᵀW(h)Φ(h))
//
//   degree ≤ 1: ∫y = l̃·I x̃,  ∫y² = x̃ᵀ W_{l̃l̃ᵀ} x̃;   degree 2: ∫y = x̃ᵀ W_Q̃ x̃
//
// where every term is a positive-time propagation (no e^{−As t}): stiff modes
// cannot overflow, and the error is a few u·k of the terms. A degree-2
// probe's ∫y² there (u·κ⁴ > 1e-10) is the same Gramian one level up: w =
// x̃⊗x̃ obeys w' = (As⊗I + I⊗As)w and y = vec(Q̃)·w, so ∫y² = w0ᵀW₄w0 with
// W₄ the Gramian of vec(Q̃)vec(Q̃)ᵀ, dimension (n + 1)², formed for
// n + 1 ≤ 8 (it is rebuilt for every new step length); past that the piece's ∫y² is the recorder's line (its ∫y
// stays closed), counted.
//
// Every step is CHECKED: its closed form's end must be the engine's end state
// (1e-9 in the energy norm of x̃), so a step that is not its mode's closed
// form (a numeric step, a corrected state) is never integrated as one. (Not
// per probe against the recorder's samples: a reading like v(in, sw) = 12 −
// 11.999999999 carries the sample's own cancellation, 1e-6 relative.) A piece with no closed form (that check; a probe that is
// not a polynomial of degree ≤ 2 of such readings; a user b_extra_fn) is the
// recorder's line and is COUNTED (`n_line`, first reason kept): simulate()
// warns by name.
//
// Time-varying sources (make_exo_mode): every source the engine propagates
// exactly is a state of an autonomous exosystem u' = S·u appended to x —
// a sine's (sin ωt, cos ωt) pair (modes ±jω), a PWL source's level (mode 0)
// and, on a step where it ramps, its slope (a Jordan block at 0: degree 1,
// the engine's level + ramp). The forced response is then part of the modal
// sums; resonance (ω on a circuit mode) is a defective As and takes the
// matrix form by the same u·κ^p rule, as does every ramp step.
// A pure observer: nothing here moves a state; with no recorder nothing is built.

#include "pulsim/dsed/period_integrals.hpp"
#include "pulsim/ir/expr.hpp"
#include "pulsim/pwl/pwl_branch_law.hpp"
#include "pulsim/record/loop_feed.hpp"
#include "pulsim/record/recorder.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <map>
#include <numbers>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace pulsim::dsed {

/// A probe as a polynomial of degree ≤ 2 in x̄ = (x, 1).
struct SegForm {
    int deg = -1;     ///< 0, 1, 2; −1: not such a polynomial
    Vector l;         ///< deg ≤ 1: y = l·x̄ (a constant is l[n])
    DenseMatrix Q;    ///< deg 2: y = x̄ᵀQx̄, symmetric (linear terms folded in through x̄_n = 1)
};

namespace seg {

using Cplx = std::complex<Real>;

[[nodiscard]] inline SegForm constant(Index n1, Real c) {
    SegForm f;
    f.deg = 0;
    f.l = Vector::Zero(n1);
    f.l[n1 - 1] = c;
    return f;
}
[[nodiscard]] inline SegForm linear(Vector l) {
    SegForm f;
    f.deg = 1;
    f.l = std::move(l);
    return f;
}
[[nodiscard]] inline DenseMatrix quadratic_of(const SegForm& f) {
    if (f.deg == 2) return f.Q;
    const Index n1 = f.l.size();
    DenseMatrix Q = DenseMatrix::Zero(n1, n1);
    Q.col(n1 - 1) += Real{0.5} * f.l;
    Q.row(n1 - 1) += Real{0.5} * f.l.transpose();
    return Q;
}
[[nodiscard]] inline SegForm scaled(SegForm f, Real k) {
    if (f.deg == 2) f.Q *= k;
    else if (f.deg >= 0) f.l *= k;
    return f;
}
/// a + k·b
[[nodiscard]] inline SegForm sum(const SegForm& a, const SegForm& b, Real k) {
    if (a.deg < 0 || b.deg < 0) return {};
    SegForm f;
    f.deg = std::max(a.deg, b.deg);
    if (f.deg <= 1) {
        f.l = a.l + k * b.l;
        f.deg = std::max(a.deg, b.deg);
    } else {
        f.Q = quadratic_of(a) + k * quadratic_of(b);
    }
    return f;
}
[[nodiscard]] inline SegForm product(const SegForm& a, const SegForm& b) {
    if (a.deg < 0 || b.deg < 0) return {};
    if (a.deg == 0) return scaled(b, a.l[a.l.size() - 1]);
    if (b.deg == 0) return scaled(a, b.l[b.l.size() - 1]);
    if (a.deg == 1 && b.deg == 1) {
        SegForm f;
        f.deg = 2;
        f.Q = Real{0.5} * (a.l * b.l.transpose() + b.l * a.l.transpose());
        return f;
    }
    return {};
}

/// The probe's program (ir::Expr, Param k = atom k) over its atoms' forms:
/// constants, +, −, ×, ÷ by a constant, ^0 / ^1 / ^2; anything else (abs,
/// min, a quotient of states …) is not a polynomial of degree ≤ 2 (deg −1).
[[nodiscard]] inline SegForm compose(std::span<const ir::Expr::Instr> prog,
                                     std::span<const SegForm> atoms, Index n1) {
    using Op = ir::Expr::Op;
    std::vector<SegForm> st;
    st.reserve(prog.size());
    for (const auto& in : prog) {
        switch (in.op) {
        case Op::Const: st.push_back(constant(n1, in.value)); break;
        case Op::Param:
            st.push_back(in.index < atoms.size() ? atoms[in.index] : SegForm{});
            break;
        case Op::Neg:
            if (st.empty()) return {};
            st.back() = scaled(std::move(st.back()), Real{-1});
            break;
        case Op::Add:
        case Op::Sub:
        case Op::Mul:
        case Op::Div:
        case Op::Pow:
        case Op::Min:
        case Op::Max:
        case Op::Atan2: {
            if (st.size() < 2) return {};
            const SegForm b = std::move(st.back());
            st.pop_back();
            SegForm& a = st.back();
            const bool bc = b.deg == 0;
            const Real cb = bc ? b.l[n1 - 1] : Real{0};
            if (in.op == Op::Add) a = sum(a, b, Real{1});
            else if (in.op == Op::Sub) a = sum(a, b, Real{-1});
            else if (in.op == Op::Mul) a = product(a, b);
            else if (in.op == Op::Div) a = bc && cb != Real{0} ? scaled(std::move(a), Real{1} / cb) : SegForm{};
            else if (in.op == Op::Pow && bc && a.deg == 0) a = constant(n1, std::pow(a.l[n1 - 1], cb));
            else if (in.op == Op::Pow && bc && cb == Real{0} && a.deg >= 0) a = constant(n1, Real{1});
            else if (in.op == Op::Pow && bc && cb == Real{1}) {}
            else if (in.op == Op::Pow && bc && cb == Real{2}) a = product(a, a);
            else a = SegForm{};
            break;
        }
        default:   // a function of a state: no polynomial
            if (st.empty()) return {};
            st.back() = SegForm{};
        }
    }
    return st.size() == 1 ? st.back() : SegForm{};
}

/// Φ = e^{A L}, I = ∫₀ᴸ Φ and, per Q in qs, W = ∫₀ᴸ Φᵀ Q Φ (see the header):
/// a Taylor start at max(‖A‖₁, ‖A‖∞)·L/2^k ≤ 1/4 and k doublings.
inline void gram_doubling(const DenseMatrix& A, Real L, std::span<const DenseMatrix* const> qs,
                          DenseMatrix& Phi, DenseMatrix& I, std::vector<DenseMatrix>& W) {
    const Index n = A.rows();
    // max(‖A‖₁, ‖A‖∞): the W series applies X ↦ AᵀX + XA, bounded by both
    const Real na = n > 0 ? std::max(A.cwiseAbs().colwise().sum().maxCoeff(),
                                     A.cwiseAbs().rowwise().sum().maxCoeff())
                          : Real{0};
    int k = 0;
    if (na * L > Real{0.25}) k = static_cast<int>(std::ceil(std::log2(na * L / Real{0.25})));
    const Real h = std::ldexp(L, -k);
    const DenseMatrix Ah = A * h;
    // (1/4)^j / j! < 1e-30 at j = 24; the W series' operator is ≤ 2‖Ah‖ ≤ 1/2
    constexpr int kTerms = 24;
    DenseMatrix T = DenseMatrix::Identity(n, n);   // Ah^j / j!
    Phi = T;
    I = h * T;
    for (int j = 1; j <= kTerms; ++j) {
        T = (T * Ah) / static_cast<Real>(j);
        Phi += T;
        I += (h / static_cast<Real>(j + 1)) * T;
    }
    W.resize(qs.size());
    for (std::size_t q = 0; q < qs.size(); ++q) {
        DenseMatrix M = *qs[q];   // h^j L^j(Q) / j!, L(X) = AᵀX + XA
        W[q] = h * M;
        for (int j = 1; j <= kTerms; ++j) {
            M = (Ah.transpose() * M + M * Ah) / static_cast<Real>(j);
            W[q] += (h / static_cast<Real>(j + 1)) * M;
        }
    }
    for (int d = 0; d < k; ++d) {
        for (auto& w : W) w += Phi.transpose() * w * Phi;
        I += Phi * I;
        Phi = Phi * Phi;
    }
}

/// make_period_mode for a circuit with time-varying sources: the state is
/// (x, u) with u the adapter's exosystem (sine oscillators, PWL levels and,
/// under `ramp`, slopes), energy scale 1 on u, so
/// As = d·[[A, Bx, b_dc], [0, S, 0], [0, 0, 0]]·d⁻¹ and x_full = [Rx, Ru]·(x, u) + rc.
/// The sources are then modes like the circuit's (±jω, 0) and every closed
/// form of SegmentMode (and its conditioning rule) applies unchanged.
template <class AdapterT, class MaskT>
[[nodiscard]] detail::PeriodMode make_exo_mode(AdapterT& ad, const MaskT& mask,
                                               const std::vector<PeriodObservable>& obs,
                                               bool ramp) {
    ad.set_mask(mask);
    const auto ex = ad.exo_inputs(ramp);
    detail::PeriodMode e;
    const DenseMatrix A = ad.A_matrix();
    const Index nx = A.rows();
    const Index q = ex.S.rows();
    const Index n = nx + q;
    e.n = n;
    e.A = DenseMatrix::Zero(n, n);
    e.A.topLeftCorner(nx, nx) = A;
    e.A.topRightCorner(nx, q) = ex.Bx;
    e.A.bottomRightCorner(q, q) = ex.S;
    e.b = Vector::Zero(n);
    e.b.head(nx) = ex.b_dc;
    e.d = Vector::Ones(n + 1);
    e.d.head(nx) = ad.energy_scale();
    e.Rx = DenseMatrix(ex.Ru.rows(), n);
    e.Rx.leftCols(nx) = ad.recover_from_state();
    e.Rx.rightCols(q) = ex.Ru;
    e.rc = ex.rc;
    const Vector di = e.d.cwiseInverse();
    e.As = DenseMatrix::Zero(n + 1, n + 1);
    e.As.topLeftCorner(n, n) = e.d.head(n).asDiagonal() * e.A * di.head(n).asDiagonal();
    e.As.topRightCorner(n, 1) = e.d.head(n).cwiseProduct(e.b);
    detail::modal_basis(e);
    detail::observable_rows(e, obs, mask);
    detail::gauge_rows(e, ad, obs, mask);
    return e;
}

}  // namespace seg

/// One mode's closed forms of a set of probe forms (in x̄): the modal
/// coefficients, or the matrix form without a modal basis; the kernels of
/// the last two segment lengths are kept (the step's, and a clipped piece's).
class SegmentMode {
public:
    /// `nx` ≥ 0: only the first nx states (and the constant) are the circuit's,
    /// the rest an exosystem's (make_exo_mode), which end_gap does not judge.
    /// Per probe: it reads a gauge island's potential (no closed form here; the line).
    std::vector<char> gauge_probe;

    SegmentMode(detail::PeriodMode e, const std::vector<SegForm>& forms, Index nx = -1)
        : e_{std::move(e)}, nx_{nx} {
        const Index n1 = e_.n + 1;
        const Vector di = e_.d.cwiseInverse();
        deg_.resize(forms.size());
        r_.resize(forms.size());
        B_.resize(forms.size());
        lt_.resize(forms.size());
        Qt_.resize(forms.size());
        for (std::size_t g = 0; g < forms.size(); ++g) {
            const auto& f = forms[g];
            deg_[g] = f.deg;
            if (f.deg < 0) continue;
            if (f.deg <= 1 && f.l.size() != n1) { deg_[g] = -1; continue; }
            if (f.deg == 2 && f.Q.rows() != n1) { deg_[g] = -1; continue; }
            if (f.deg <= 1) {
                lt_[g] = f.l.cwiseProduct(di);
                if (e_.modal) r_[g] = e_.V.transpose() * lt_[g].template cast<seg::Cplx>();
            } else {
                Qt_[g] = di.asDiagonal() * f.Q * di.asDiagonal();
                if (e_.modal) {
                    B_[g] = e_.V.transpose() * Qt_[g].template cast<seg::Cplx>() * e_.V;
                }
            }
        }
    }

    /// The extremes of a degree-1 probe g over the piece [s0, s0 + L] of the step,
    /// strictly inside it (release finding F-Y-3: a window read at the step ends missed
    /// an LC peak, 19.836 V against 19.898 V). y(s) = Re Σ α_i e^{μ_i s} (modal form,
    /// u·κ ≤ the bar); dropping the constant (μ = 0) and terms below 64u·Σ|α|, the
    /// stationary points have a closed form when what is left is
    ///   one real mode or none        none inside (monotone);
    ///   two real modes               e^{(μ1−μ2)s} = −α2μ2 / (α1μ1): at most one;
    ///   one conjugate pair (σ ± jω)  y' ∝ e^{σs} cos(ωs + φ), φ = arg(αμ):
    ///                                s_k = (π/2 − φ + kπ)/ω, the first and last two
    ///                                (|y − c| is monotone in k: e^{σ s_k}).
    /// Each candidate is the full modal sum at it. out = {min, s_min, max, s_max} (NaN
    /// where no interior point), relative to s0. False: no closed form (the caller keeps
    /// the step ends and counts it).
    ///
    /// Any other sum, and a degree-2 probe (y = ζᵀBζ: terms ζ_iζ_jB_ij e^{(μ_i+μ_j)s}),
    /// takes grid_extrema_() (an LLC's i(Lr) read 0.914 A at the step ends for a 5.885 A peak).
    bool extremum(std::size_t g, Real s0, Real L, Real* out) {
        constexpr Real nan = std::numeric_limits<Real>::quiet_NaN();
        out[0] = out[1] = out[2] = out[3] = nan;
        if (deg_[g] < 1 || deg_[g] > 2 || !(L > 0)) return false;
        if (!modal_ok_(deg_[g])) return stepped_extremum_(g, s0, L, out);
        if (s0 == Real{0} && monotone_piece_(g, L)) return true;
        const Eigen::VectorXcd zs = z_.cwiseProduct((e_.mu * s0).array().exp().matrix());
        Eigen::VectorXcd a, mu;
        if (deg_[g] == 1) {
            a = r_[g].cwiseProduct(zs);
            mu = e_.mu;
        } else {
            const Index n1 = zs.size();
            a.resize(n1 * n1);
            mu.resize(n1 * n1);
            for (Index i = 0; i < n1; ++i)
                for (Index j = 0; j < n1; ++j) {
                    a[i * n1 + j] = zs[i] * B_[g](i, j) * zs[j];
                    mu[i * n1 + j] = e_.mu[i] + e_.mu[j];
                }
        }
        // the bar against the smaller of the sums at the piece's two ends: a large term that
        // decays within the piece (a 1e-18 s parasitic) must not hide the slow ones
        // (they read 0.106 A for a 2.095 A swing)
        const Eigen::VectorXcd aL = a.cwiseProduct((mu * L).array().exp().matrix());
        const Real tot = std::min(a.cwiseAbs().sum(), aL.cwiseAbs().sum());
        std::vector<Index> live;
        for (Index i = 0; i < a.size(); ++i)
            if (mu[i] != seg::Cplx{0} && std::max(std::abs(a[i]), std::abs(aL[i])) >
                                             64 * std::numeric_limits<Real>::epsilon() * tot)
                live.push_back(i);
        const auto y_at = [&](Real s) {
            return a.cwiseProduct((mu * s).array().exp().matrix()).sum().real();
        };
        const auto take = [&](Real s) {
            if (!(s > 0 && s < L)) return;
            const Real y = y_at(s);
            if (!(y >= out[0])) { out[0] = y; out[1] = s; }
            if (!(y <= out[2])) { out[2] = y; out[3] = s; }
        };
        const auto real_mode = [&](Index i) { return mu[i].imag() == 0; };
        if (live.size() <= 1 && (live.empty() || real_mode(live[0]))) return true;
        if (live.size() == 2 && real_mode(live[0]) && real_mode(live[1])) {
            const Real m1 = mu[live[0]].real(), m2 = mu[live[1]].real();
            const Real r = -(a[live[1]].real() * m2) / (a[live[0]].real() * m1);
            if (r > 0 && m1 != m2) take(std::log(r) / (m1 - m2));
            return true;
        }
        if (live.size() == 2 && mu[live[0]] == std::conj(mu[live[1]])) {
            const Index i = mu[live[0]].imag() > 0 ? live[0] : live[1];
            const Real w = mu[i].imag();
            const Real phi = std::arg(a[i] * mu[i]);
            constexpr Real pi = std::numbers::pi_v<Real>;
            // the first k with s_k > 0, and the last with s_k < L
            const Real k0 = std::floor((phi - pi / 2) / pi) + 1;
            const Real k1 = std::floor((w * L + phi - pi / 2) / pi);
            for (Real k : {k0, k0 + 1, k1 - 1, k1})
                if (k >= k0 && k <= k1) take((pi / 2 - phi + k * pi) / w);
            return true;
        }
        // any other sum: y on a marching grid of π/4 over the fastest term still above the
        // 64u bar there (a decaying term drops out once |a| e^{Re μ s} is below it); each
        // discrete extremum refined on y itself (grid_extrema_)
        constexpr Real pi = std::numbers::pi_v<Real>;
        const Real bar = 64 * std::numeric_limits<Real>::epsilon() * tot;
        std::vector<Real> life(live.size());   // s past which term k is below the bar
        for (std::size_t k = 0; k < live.size(); ++k) {
            const Real re = mu[live[k]].real();
            life[k] = re < 0 ? std::log(std::abs(a[live[k]]) / bar) / -re
                             : std::numeric_limits<Real>::infinity();
        }
        std::vector<Real> gs{0}, gy{y_at(0)};
        while (gs.back() < L) {
            if (static_cast<int>(gs.size()) > kExtremumGrid) return false;   // counted: never silent
            Real rate = 0;
            for (std::size_t k = 0; k < live.size(); ++k)
                if (gs.back() < life[k]) rate = std::max(rate, std::abs(mu[live[k]]));
            gs.push_back(rate > 0 ? std::min(L, gs.back() + pi / (4 * rate)) : L);
            gy.push_back(y_at(gs.back()));
        }
        // a cell where |y'| stays above its drop bound M·(c − a) is monotone: no interior
        // extremum (M ≥ |y''| over the cell; the terms below the bar move y by < 64u·tot).
        // Without it the end cells' golden searches were ~85 % of a bridge's run with recorders.
        const auto monotone = [&](Real ca, Real cc) {
            Real d = 0, err = 0, m2 = 0;
            for (const Index i : live) {
                const seg::Cplx ai = a[i] * mu[i] * std::exp(mu[i] * ca);
                d += ai.real();
                err += std::abs(ai);
                m2 += std::abs(a[i]) * std::norm(mu[i]) *
                      std::exp(std::max(mu[i].real() * ca, mu[i].real() * cc));
            }
            return std::abs(d) - 64 * std::numeric_limits<Real>::epsilon() * err > m2 * (cc - ca);
        };
        grid_extrema_(gs, gy, y_at, out, monotone);
        return true;
    }

    [[nodiscard]] const detail::PeriodMode& mode() const noexcept { return e_; }
    [[nodiscard]] Index n() const noexcept { return e_.n; }

    /// The step's start x0 (reduced): its modal coordinates, or x̃0.
    void start(const Vector& x0) {
        xt0_ = e_.d.cwiseProduct(detail::augment(x0));
        if (e_.modal) z_ = e_.Vi * xt0_.template cast<seg::Cplx>();
        za_.resize(0);
        ends_L_ = std::numeric_limits<Real>::quiet_NaN();
    }

    /// The closed form's end after L against the engine's end x1, in the
    /// energy norm of the augmented coordinates: ‖x̃(L) − x̃1‖ / (‖x̃0‖ + ‖x̃1‖).
    [[nodiscard]] Real end_gap(Real L, const Vector& x1) {
        const Vector xt1 = e_.d.cwiseProduct(detail::augment(x1));
        Vector xe;
        if (e_.modal) {
            const Kern& k = kern_of_(L);
            xe = (e_.V * z_.cwiseProduct(k.E)).real();
        } else {
            xe = gram_of_(L).Phi * xt0_;
        }
        if (nx_ < 0) return (xe - xt1).norm() / (xt0_.norm() + xt1.norm());
        // the circuit's part only: a source's level (V) or slope (V/s, 5e5 on
        // a 20 us edge) next to √m-scaled states would make any gap pass
        const auto circ = [&](const Vector& v) {
            return std::sqrt(v.head(nx_).squaredNorm() + v[e_.n] * v[e_.n]);
        };
        return circ(xe - xt1) / (circ(xt0_) + circ(xt1));
    }

    /// Form g over [s0, s0 + L] from the start: out = {∫y, ∫y², y(s0),
    /// y(s0 + L)}, mag = the magnitudes of the terms summed for out[2],
    /// out[3]. False (why set): no closed form for it.
    bool integrate(std::size_t g, Real s0, Real L, Real* out, Real* mag, const char** why) {
        const int dg = deg_[g];
        if (dg < 0) { *why = "not a polynomial of degree <= 2 in readings affine in the state"; return false; }
        if (dg == 0) {
            const Real c = lt_[g][e_.n];
            out[0] = c * L; out[1] = c * c * L; out[2] = out[3] = c;
            mag[0] = mag[1] = std::abs(c);
            return true;
        }
        // the modal sums of a product of p modal expansions carry u·κ^p:
        // degree 1 ∫y² and degree 2 ∫y are p = 2, degree 2 ∫y² is p = 4;
        // and the sums' own cancellation (sums_ok_) is checked after them
        if (dg == 1) {
            if (modal_ok_(2) && modal_(g, dg, s0, L, out, mag, true)) return true;
            return matrix_(g, dg, s0, L, out, mag);
        }
        if (modal_ok_(4) && modal_(g, dg, s0, L, out, mag, true)) return true;
        if (e_.n + 1 <= kKronMax) return matrix_(g, dg, s0, L, out, mag);
        // too large for the Kronecker square: ∫y closed, ∫y² the line
        const bool ok = (modal_ok_(2) && modal_(g, dg, s0, L, out, mag, false))
                        || matrix_(g, dg, s0, L, out, mag);
        if (ok) *why = kNoFourth;
        return ok;
    }

    /// The largest n + 1 whose degree-2 ∫y² takes the Kronecker matrix form
    /// (a Gramian of dimension (n + 1)²).
    static constexpr Index kKronMax = 8;   // 64²: rebuilt per new step length
    /// extremum()'s grid cells per piece past which it gives no extremum (the caller counts it).
    static constexpr int kExtremumGrid = 4096;
    /// out[1] when the square has no closed form here (the recorder takes
    /// its line for ∫y² only), and the reason integrate() then gives.
    static constexpr const char* kNoFourth =
        "the square of a degree-2 probe on a mode with more than 7 states whose modal sum is "
        "too ill-conditioned for it (u*kappa^4 or its terms' cancellation > 1e-10)";

private:
    detail::PeriodMode e_;
    Index nx_ = -1;
    std::vector<int> deg_;
    std::vector<Eigen::VectorXcd> r_;
    std::vector<Eigen::MatrixXcd> B_;
    std::vector<Vector> lt_;
    std::vector<DenseMatrix> Qt_;
    Vector xt0_;
    Eigen::VectorXcd z_, zeta_, alpha_;
    Vector xa_, xb_;   // |x̃| at the piece's ends (modal_'s gate), for (ends_s0_, ends_L_)
    Real ends_s0_ = 0, ends_L_ = std::numeric_limits<Real>::quiet_NaN();
    Eigen::MatrixXcd beta_;

    struct Kern {
        Real L = std::numeric_limits<Real>::quiet_NaN();
        Eigen::VectorXcd p1, E;
        Eigen::MatrixXcd P2, P4, EE;
        // the cancellation gate's |kernels| (sums_ok_), with the kernels' lifetime
        Vector p1a;
        DenseMatrix P2a, P4a;
        bool have4 = false;
    };
    std::array<Kern, 2> kern_;
    std::size_t kern_last_ = 0;

    Kern& kern_of_(Real L) {
        for (std::size_t s = 0; s < 2; ++s) {
            if (kern_[s].L == L) { kern_last_ = s; return kern_[s]; }
        }
        const std::size_t s = 1 - kern_last_;
        Kern& k = kern_[s];
        k.L = L;
        k.have4 = false;
        detail::phi1_kernel(e_.mu, L, k.p1);
        detail::phi1_pair_kernel(e_.mu, L, k.P2);
        k.E = (e_.mu * L).array().exp().matrix();
        k.EE = k.E * k.E.transpose();
        k.p1a = k.p1.cwiseAbs();
        k.P2a = k.P2.cwiseAbs();
        kern_last_ = s;
        return k;
    }
    // the quartic kernel over the pairs p = (i <= j): Lφ₁((σ_p + σ_q) L)
    void quartic_(Kern& k) {
        if (k.have4) return;
        const Index n1 = e_.mu.size();
        const Index M = n1 * (n1 + 1) / 2;
        Eigen::VectorXcd sig(M);
        for (Index i = 0, p = 0; i < n1; ++i) {
            for (Index j = i; j < n1; ++j) sig[p++] = e_.mu[i] + e_.mu[j];
        }
        detail::phi1_pair_kernel(sig, k.L, k.P4);
        k.P4a = k.P4.cwiseAbs();
        k.have4 = true;
    }

    /// The interior extremes of y over (0, L) from its values y[k] at the grid s[k] (cells no
    /// wider than π/4 of the fastest live term): each discrete extremum (at an end, once the
    /// midpoint of its cell passes it) is refined by parabolic / golden steps on y(s) = y_fn(s)
    /// to 1e-7 of its cell, into out = {min, s_min, max, s_max}. Values only: y' cancels on an
    /// ill-conditioned or stiff mode (it put an LLC's trough 48 ns off, 0.009 A). monotone(a, c):
    /// true only where y is proven monotone over the end cell [a, c] (its search is skipped).
    template <class F, class M>
    static void grid_extrema_(const std::vector<Real>& gs, const std::vector<Real>& gy, F&& y_fn,
                              Real* out, M&& monotone) {
        const std::size_t n = gs.size() - 1;
        const Real L = gs[n];
        for (const Real sg : {Real{1}, Real{-1}}) {   // sg·y minimised: the min, then the max
            for (std::size_t k = 0; k <= n; ++k) {
                const Real f = sg * gy[k];
                if (!((k == 0 || f <= sg * gy[k - 1]) && (k == n || f <= sg * gy[k + 1]))) continue;
                const std::size_t ka = k == 0 ? 0 : k - 1, kc = k == n ? n : k + 1;
                Real a = gs[ka], c = gs[kc], b = gs[k], fb = f;
                Real fa = sg * gy[ka], fc = sg * gy[kc];
                if (k == 0 || k == n) {
                    if (monotone(a, c)) continue;   // the end itself: the caller's value
                    // an end below its neighbour: an interior extremum of the end cell can
                    // still lie next to it (a peak 60 ns into a 700 ns cell); golden search
                    // over the cell, kept only if it goes below the end. It only detects: to
                    // 1e-3 of the cell (15 steps, not 34), the refinement below takes the found
                    // bracket to 1e-7 of it (an LLC's recorders cost +118 %, most of it here).
                    // A probe 1e-4 of the cell from the end missed a minimum 57 ns inside
                    // (two coupled inductors: 37.76228 for 37.75974): a cell can hold two.
                    constexpr Real gr = Real{0.381966011250105};
                    Real lo = a, hi = c, u = lo + gr * (hi - lo), w = hi - gr * (hi - lo);
                    Real fu = sg * y_fn(u), fw = sg * y_fn(w);
                    for (int it = 0; it < 60 && hi - lo > 1e-3 * (c - a); ++it) {
                        if (fu < fw) { hi = w; w = u; fw = fu; u = lo + gr * (hi - lo); fu = sg * y_fn(u); }
                        else { lo = u; u = w; fu = fw; w = hi - gr * (hi - lo); fw = sg * y_fn(w); }
                    }
                    const Real m = fu < fw ? u : w, fm = std::min(fu, fw);
                    if (!(fm < fb)) continue;   // the end itself: the caller's value
                    b = m;
                    fb = fm;
                    a = lo;
                    c = hi;
                    fa = sg * y_fn(a);
                    fc = sg * y_fn(c);
                }
                const Real tol = 1e-7 * (c - a);
                for (int it = 0; it < 100 && c - a > tol; ++it) {
                    // the parabola's vertex through (a, b, c), else the golden point of the wider side
                    const Real r = (b - a) * (fb - fc), q = (b - c) * (fb - fa);
                    Real u = b - ((b - a) * r - (b - c) * q) / (2 * (r - q));
                    const Real tiny = 1e-3 * (c - a);
                    if (!(u > a + tiny && u < c - tiny) || std::abs(u - b) < tiny) {
                        u = (b - a > c - b) ? b - Real{0.381966} * (b - a) : b + Real{0.381966} * (c - b);
                    }
                    const Real fu = sg * y_fn(u);
                    if (fu < fb) {
                        (u < b ? c : a) = b;
                        (u < b ? fc : fa) = fb;
                        b = u;
                        fb = fu;
                    } else {
                        (u < b ? a : c) = u;
                        (u < b ? fa : fc) = fu;
                    }
                }
                const Real y = sg * fb;
                if (b > 0 && b < L) {
                    if (!(y >= out[0])) { out[0] = y; out[1] = b; }
                    if (!(y <= out[2])) { out[2] = y; out[3] = b; }
                }
            }
        }
    }

    /// extremum() where the modal sum is too ill-conditioned (an LLC's mode, kappa 6e7): the
    /// propagator's own Phi(h) (gram_doubling) marches x̃ over cells of π/4 of the fastest
    /// eigenvalue (a real one only while e^{Re μ L} is above e^-50); each discrete extremum of
    /// y = l̃·x̃ (degree 2: x̃ᵀQ̃x̃) is refined by parabolic / golden steps on y, each point
    /// propagated by Phi. Values only: y' = l̃·As·x̃ cancels on the stiff rows (it put an
    /// LLC's trough 48 ns off, 0.009 A). shortcut: a real mode faster than 50/L is skipped (its
    /// transient ends within the piece's first 2 %); upgrade if a recorder needs that spike.
    bool stepped_extremum_(std::size_t g, Real s0, Real L, Real* out) {
        const Index n1 = e_.n + 1;
        if (e_.mu.size() != n1) return false;
        constexpr Real pi = std::numbers::pi_v<Real>;
        Real rate = 0;
        for (Index i = 0; i < n1; ++i) {
            rate = std::max(rate, std::abs(e_.mu[i].imag()));
            if (std::abs(e_.mu[i].real()) * L < 50) rate = std::max(rate, std::abs(e_.mu[i].real()));
        }
        const Real cells = std::max(Real{2}, std::ceil(rate * L / (pi / 4)));
        if (!(cells <= kExtremumGrid)) return false;
        std::vector<DenseMatrix> none;
        DenseMatrix P, I0;
        const bool d1 = deg_[g] == 1;
        const auto y_of = [&](const Vector& v) { return d1 ? lt_[g].dot(v) : v.dot(Qt_[g] * v); };
        const Real h = L / cells;
        const auto n = static_cast<Index>(cells);
        std::vector<Vector> xs(static_cast<std::size_t>(n) + 1);
        std::vector<Real> ys(xs.size());
        if (s0 != Real{0}) seg::gram_doubling(e_.As, s0, {}, P, I0, none);
        xs[0] = s0 != Real{0} ? Vector(P * xt0_) : xt0_;
        // Φ(h/2^j), j = 0..kLadder, from one scaling-and-squaring (a point inside a cell is
        // then at most kLadder matrix-vector products from the cell's start, not a fresh
        // e^{As s}: that was +63 % of an LLC's run with recorders)
        phi_ladder_(h);
        for (Index k = 0; k <= n; ++k) {
            if (k > 0) xs[k] = ladder_[0] * xs[k - 1];
            ys[k] = y_of(xs[k]);
        }
        std::vector<Real> gs(xs.size());
        for (Index k = 0; k <= n; ++k) gs[static_cast<std::size_t>(k)] = k == n ? L : k * h;
        Vector v, w;
        grid_extrema_(gs, ys, [&](Real s) {
            const auto k = static_cast<std::size_t>(std::min<Real>(std::floor(s / h), Real(n - 1)));
            // s − gs[k] on the dyadic grid h/2^kLadder (≤ 3e-8 of the cell: the value moves
            // by (3e-8·hω)², below the refinement's own 1e-7 bracket)
            const Real m = std::round(std::clamp((s - gs[k]) / h, Real{0}, Real{1}) *
                                      std::ldexp(Real{1}, kLadder));
            v = xs[k];
            if (m >= std::ldexp(Real{1}, kLadder)) return y_of(ladder_[0] * v);
            auto bits = static_cast<std::uint64_t>(m);
            for (int j = kLadder; j >= 1 && bits != 0; --j, bits >>= 1) {
                if (bits & 1U) { w.noalias() = ladder_[static_cast<std::size_t>(j)] * v; v.swap(w); }
            }
            return y_of(v);
        }, out, [](Real, Real) { return false; });
        // the extremes found: their values from one e^{As d} off the cell's start, as the
        // search's points were before the ladder (its products carry a few more ulps)
        for (int q : {0, 2}) {
            if (std::isnan(out[q + 1])) continue;
            const Real s = out[q + 1];
            const auto k = static_cast<std::size_t>(std::min<Real>(std::floor(s / h), Real(n - 1)));
            seg::gram_doubling(e_.As, s - gs[k], {}, P, I0, none);
            out[q] = y_of(Vector(P * xs[k]));
        }
        return true;
    }

    /// A piece from the step's start proven monotone in the modal form (y = Re Σ a_i e^{μ_i s},
    /// a = r∘z; degree 2: a_ij = z_i B_ij z_j at μ_i + μ_j): |y'(s)| ≥ |Σ a μ| − s·Σ|a||μ|² e^{max(0,
    /// Re μ)s} stays above the rounding of y'(0) over [0, L]; terms below the 64u bar are left out
    /// as in extremum(). Per probe constants, no allocation: the full set-up and search of a
    /// monotone piece was ~85 % of a bridge's run with recorders (3.1.0 read its ends only).
    struct Mono {
        bool built = false;
        Eigen::VectorXcd rm;        // r∘μ              degree 2: B∘(μ_i + μ_j)
        Eigen::MatrixXcd Bm;
        Vector ra, c;               // |r|, |r|∘|μ|²    degree 2: |B|, |B|∘|μ_i + μ_j|²
        DenseMatrix Ba, C;
    };
    std::vector<Mono> mono_;
    Vector za_;   // |z|, per step (start() clears it)
    bool monotone_piece_(std::size_t g, Real L) {
        const Index n1 = z_.size();
        const Eigen::VectorXcd& mu = e_.mu;
        if (mu.size() != n1 || n1 == 0) return false;
        if (za_.size() != n1) za_ = z_.cwiseAbs();
        if (mono_.size() != deg_.size()) mono_.resize(deg_.size());
        Mono& m = mono_[g];
        const bool d1 = deg_[g] == 1;
        if (!m.built) {
            if (d1) {
                m.rm = r_[g].cwiseProduct(mu);
                m.ra = r_[g].cwiseAbs();
                m.c = m.ra.cwiseProduct(mu.cwiseAbs2());
            } else {
                m.Bm.resize(n1, n1);
                m.Ba = B_[g].cwiseAbs();
                m.C.resize(n1, n1);
                for (Index i = 0; i < n1; ++i)
                    for (Index j = 0; j < n1; ++j) {
                        m.Bm(i, j) = B_[g](i, j) * (mu[i] + mu[j]);
                        m.C(i, j) = m.Ba(i, j) * std::norm(mu[i] + mu[j]);
                    }
            }
            m.built = true;
        }
        constexpr Real u64 = 64 * std::numeric_limits<Real>::epsilon();
        Real d = 0, err = 0, m2 = 0;
        const auto term = [&](Real ai, Real bar, const seg::Cplx& t, Real ci, Real re) {
            if (!(ai > bar)) return;
            d += t.real();
            err += std::abs(t);
            m2 += re > 0 ? ci * std::exp(re * L) : ci;
        };
        if (d1) {
            const Real bar = u64 * za_.dot(m.ra);
            for (Index i = 0; i < n1; ++i)
                term(za_[i] * m.ra[i], bar, m.rm[i] * z_[i], za_[i] * m.c[i], mu[i].real());
        } else {
            const Real bar = u64 * za_.dot(m.Ba * za_);
            for (Index i = 0; i < n1; ++i)
                for (Index j = 0; j < n1; ++j)
                    term(za_[i] * m.Ba(i, j) * za_[j], bar, z_[i] * m.Bm(i, j) * z_[j],
                         za_[i] * m.C(i, j) * za_[j], mu[i].real() + mu[j].real());
        }
        return std::abs(d) - u64 * err > m2 * L;
    }

    /// stepped_extremum_'s dyadic levels below a cell
    static constexpr int kLadder = 25;
    std::vector<DenseMatrix> ladder_;
    /// ladder_[j] = Φ(h/2^j), j = 0..kLadder: gram_doubling's Taylor start at h/2^k
    /// (‖As‖h/2^k ≤ 1/4) and its squarings up to h; the finer levels each their own Taylor
    /// sum (squaring from a finer start than needed adds ~2^extra·u: it read 5.6e-6 off).
    void phi_ladder_(Real h) {
        const DenseMatrix& A = e_.As;
        const Index n = A.rows();
        const Real na = n > 0 ? std::max(A.cwiseAbs().colwise().sum().maxCoeff(),
                                         A.cwiseAbs().rowwise().sum().maxCoeff())
                              : Real{0};
        int k = 0;
        if (na * h > Real{0.25}) k = static_cast<int>(std::ceil(std::log2(na * h / Real{0.25})));
        const auto taylor = [&](Real dt) {   // ‖A dt‖ ≤ 1/4: terms until they pass below 1e-18 of the sum
            const DenseMatrix Ah = A * dt;
            DenseMatrix T = DenseMatrix::Identity(n, n), Phi = T;
            for (int j = 1; j <= 24; ++j) {
                T = (T * Ah) / static_cast<Real>(j);
                Phi += T;
                if (T.cwiseAbs().maxCoeff() < Real{1e-18} * Phi.cwiseAbs().maxCoeff()) break;
            }
            return Phi;
        };
        ladder_.resize(kLadder + 1);
        for (int d = kLadder; d > k; --d) ladder_[static_cast<std::size_t>(d)] = taylor(std::ldexp(h, -d));
        DenseMatrix Phi = taylor(std::ldexp(h, -k));
        for (int d = k; d >= 0; --d) {   // Phi = Φ(h/2^d)
            if (d <= kLadder) ladder_[static_cast<std::size_t>(d)] = Phi;
            if (d > 0) Phi = Phi * Phi;
        }
    }

    [[nodiscard]] bool modal_ok_(int p) const noexcept {
        return e_.modal && kExactRoundoff * std::pow(e_.kappa, p) <= kExactTierBound;
    }

    bool modal_(std::size_t g, int dg, Real s0, Real L, Real* out, Real* mag, bool sq) {
        const Index n1 = e_.n + 1;
        const Eigen::VectorXcd* zp = &z_;
        if (s0 != Real{0}) {
            zeta_ = z_.cwiseProduct((e_.mu * s0).array().exp().matrix());
            zp = &zeta_;
        }
        Kern& k = kern_of_(L);
        // the cancellation gate (sums_ok_) reads only exosystem modes
        const bool gate = nx_ >= 0;
        // |state| at both ends (the sums' natural scale, sums_ok_): once per
        // piece, shared by every probe
        if (gate && !(ends_L_ == L && ends_s0_ == s0)) {
            xa_ = (e_.V * *zp).real().cwiseAbs();
            xb_ = (e_.V * zp->cwiseProduct(k.E)).real().cwiseAbs();
            ends_L_ = L;
            ends_s0_ = s0;
        }
        const Vector& xa = xa_;
        const Vector& xb = xb_;
        if (dg == 1) {
            alpha_ = r_[g].cwiseProduct(*zp);
            out[0] = alpha_.cwiseProduct(k.p1).sum().real();
            out[1] = (alpha_.transpose() * k.P2 * alpha_)(0).real();
            out[2] = alpha_.sum().real();
            out[3] = alpha_.cwiseProduct(k.E).sum().real();
            mag[0] = alpha_.cwiseAbs().sum();
            mag[1] = alpha_.cwiseProduct(k.E).cwiseAbs().sum();
            if (!gate) return true;
            const Vector la = lt_[g].cwiseAbs();
            const Real ys = std::max(la.dot(xa), la.dot(xb));
            const Vector aa = alpha_.cwiseAbs();
            return sums_ok_(aa.dot(k.p1a), ys * L)
                   && sums_ok_(aa.dot(k.P2a * aa), ys * ys * L);
        }
        beta_ = B_[g].cwiseProduct(*zp * zp->transpose());
        out[0] = beta_.cwiseProduct(k.P2).sum().real();
        out[2] = beta_.sum().real();
        const Eigen::MatrixXcd& EE = k.EE;
        out[3] = beta_.cwiseProduct(EE).sum().real();
        mag[0] = beta_.cwiseAbs().sum();
        mag[1] = beta_.cwiseProduct(EE).cwiseAbs().sum();
        Real ys = Real{0};
        if (gate) {
            const DenseMatrix Qa = Qt_[g].cwiseAbs();
            ys = std::max(xa.dot(Qa * xa), xb.dot(Qa * xb));
            if (!sums_ok_(beta_.cwiseAbs().cwiseProduct(k.P2a).sum(), ys * L)) return false;
        }
        if (!sq) {
            out[1] = std::numeric_limits<Real>::quiet_NaN();
            return true;
        }
        quartic_(k);
        const Index M = n1 * (n1 + 1) / 2;
        Eigen::VectorXcd gam(M);
        for (Index i = 0, p = 0; i < n1; ++i) {
            for (Index j = i; j < n1; ++j) gam[p++] = i == j ? beta_(i, i) : beta_(i, j) + beta_(j, i);
        }
        out[1] = (gam.transpose() * k.P4 * gam)(0).real();
        if (!gate) return true;
        const Vector ga = gam.cwiseAbs();
        return sums_ok_(ga.dot(k.P4a * ga), ys * ys * L);
    }

    // A modal sum whose terms (|·| summed: `terms`) cancel by more than
    // 1e-10/u against the probe's own scale over the piece (`natural`, from
    // the states at its ends) is taken in the matrix form. κ₂(V) does not
    // see it: near a resonance the source's forced response and the free
    // response are each 30x the state (a series LC 1e-3 off its frequency:
    // the degree-2 square's modal sum was 6.6e-10 off with κ = 10).
    // Only with an exosystem (nx_ >= 0): there the forced and free responses
    // cancel; on a DC mode the ends' scale is ~0 at every diode's zero
    // current and the gate only re-routed pieces whose two forms agree to
    // the rounding of the circuit's scale (DCM buck: i(D1)'s period rms
    // moved 8e-10 of its 3e-4 A = 2.6e-13 A), so DC modes keep κ alone.
    [[nodiscard]] bool sums_ok_(Real terms, Real natural) const noexcept {
        return nx_ < 0 || kExactRoundoff * terms <= kExactTierBound * natural;
    }

    // the matrix form (no modal basis): degree 1, and degree 2's ∫y
    struct Gram {
        Real L = std::numeric_limits<Real>::quiet_NaN();
        DenseMatrix Phi, I;
        std::vector<DenseMatrix> W;   // per form g (degree 1: l̃l̃ᵀ; degree 2: Q̃), sized lazily
        std::vector<DenseMatrix> W4;  // degree 2: the Kronecker Gramian of vec(Q̃)vec(Q̃)ᵀ
        std::vector<char> have;
    };
    std::array<Gram, 2> gram_;
    std::size_t gram_last_ = 0;
    DenseMatrix phi_s0_;

    Gram& gram_of_(Real L) {
        for (std::size_t s = 0; s < 2; ++s) {
            if (gram_[s].L == L) { gram_last_ = s; return gram_[s]; }
        }
        const std::size_t s = 1 - gram_last_;
        Gram& gm = gram_[s];
        gm.L = L;
        std::vector<DenseMatrix> none;
        seg::gram_doubling(e_.As, L, {}, gm.Phi, gm.I, none);
        gm.W.assign(deg_.size(), DenseMatrix{});
        gm.W4.assign(deg_.size(), DenseMatrix{});
        gm.have.assign(deg_.size(), 0);
        gram_last_ = s;
        return gm;
    }

    bool matrix_(std::size_t g, int dg, Real s0, Real L, Real* out, Real* mag) {
        Vector xs = xt0_;
        if (s0 != Real{0}) {
            std::vector<DenseMatrix> none;
            DenseMatrix I0;
            seg::gram_doubling(e_.As, s0, {}, phi_s0_, I0, none);
            xs = phi_s0_ * xt0_;
        }
        Gram& gm = gram_of_(L);
        if (!gm.have[g]) {
            const DenseMatrix Q = dg == 1 ? DenseMatrix(lt_[g] * lt_[g].transpose()) : Qt_[g];
            const DenseMatrix* qs[1] = {&Q};
            DenseMatrix Phi, I;
            std::vector<DenseMatrix> W;
            seg::gram_doubling(e_.As, L, qs, Phi, I, W);
            gm.W[g] = std::move(W[0]);
            if (dg == 2 && e_.n + 1 <= kKronMax) {
                // w = x̃ ⊗ x̃: w' = (As ⊗ I + I ⊗ As) w, y = vec(Q̃)·w, so
                // ∫y² = w0ᵀ W4 w0 with W4 the Gramian of vec(Q̃)vec(Q̃)ᵀ
                const Index n1 = e_.n + 1;
                const DenseMatrix I1 = DenseMatrix::Identity(n1, n1);
                DenseMatrix AK(n1 * n1, n1 * n1);
                for (Index i = 0; i < n1; ++i) {
                    for (Index j = 0; j < n1; ++j) {
                        AK.block(i * n1, j * n1, n1, n1) = e_.As(i, j) * I1;
                        if (i == j) AK.block(i * n1, j * n1, n1, n1) += e_.As;
                    }
                }
                const Eigen::Map<const Vector> q(Q.data(), n1 * n1);
                const DenseMatrix QK = q * q.transpose();
                const DenseMatrix* qk[1] = {&QK};
                seg::gram_doubling(AK, L, qk, Phi, I, W);
                gm.W4[g] = std::move(W[0]);
            }
            gm.have[g] = 1;
        }
        const Vector xe = gm.Phi * xs;
        if (dg == 2) {
            const DenseMatrix& Q = Qt_[g];
            out[0] = xs.dot(gm.W[g] * xs);
            if (gm.W4[g].size() > 0) {
                Vector w(xs.size() * xs.size());
                for (Index i = 0; i < xs.size(); ++i) w.segment(i * xs.size(), xs.size()) = xs[i] * xs;
                out[1] = w.dot(gm.W4[g] * w);
            } else {
                out[1] = std::numeric_limits<Real>::quiet_NaN();
            }
            out[2] = xs.dot(Q * xs);
            out[3] = xe.dot(Q * xe);
            mag[0] = (Q.cwiseAbs() * xs.cwiseAbs()).dot(xs.cwiseAbs());
            mag[1] = (Q.cwiseAbs() * xe.cwiseAbs()).dot(xe.cwiseAbs());
            return true;
        }
        const Vector& l = lt_[g];
        out[0] = l.dot(gm.I * xs);
        out[1] = xs.dot(gm.W[g] * xs);
        out[2] = l.dot(xs);
        out[3] = l.dot(xe);
        mag[0] = l.cwiseProduct(xs).cwiseAbs().sum();
        mag[1] = l.cwiseProduct(xe).cwiseAbs().sum();
        return true;
    }
};

/// The recorders' segment source on the exact engine (record::SegmentSource):
/// the readings of a record::LoopFeed as forms, the probes composed per mode,
/// one accepted step at a time (`begin` before the feed samples it).
template <class AdapterT>
class ExactSegmentSource final : public record::SegmentSource {
public:
    using MaskT = topology::SwitchStateMask;

    ExactSegmentSource(AdapterT& ad, const record::LoopFeed& feed)
        : ad_{ad}, dyn_{ad.has_dynamic_sources()} {
        if (ad.has_user_source_fn()) {
            off_ = "the circuit has a user source function (b_extra_fn: no closed form)";
        }
        using L = record::DeviceCurrent::Law;
        const auto obs_of = [](const record::LinearReading& r) {
            PeriodObservable o;
            for (std::size_t k = 0; k < r.cols.size(); ++k) {
                o.w.emplace_back(r.cols[k], r.coef[k] / r.div);
            }
            return o;
        };
        for (const auto& r : feed.readings()) {
            Reading rd;
            if (r.dev.law == L::None) {
                rd.deg = r.product ? 2 : 1;
                rd.a = add_(obs_of(r.a));
                if (r.product) rd.b = add_(obs_of(r.b));
            } else if (r.dev.law == L::Pwl) {
                const auto& law = r.dev.pwl;
                PeriodObservable i;
                if (law.var >= 0) {
                    i.w.emplace_back(law.var, Real{1});
                } else {
                    if (law.from >= 0) i.w.emplace_back(law.from, Real{1});
                    if (law.to >= 0) i.w.emplace_back(law.to, Real{-1});
                    i.bit = static_cast<int>(law.bit);
                    i.g_on = law.g_on;
                    i.g_off = law.g_off;
                    i.v_on = law.diode ? law.v_f : Real{0};
                }
                rd.deg = r.dev.power ? 2 : 1;
                rd.a = add_(std::move(i));
                if (r.dev.power) rd.b = add_(obs_of(r.a));
            } else if (r.dev.law == L::Constant) {
                rd.c = ad.pool().current_source_params(r.dev.branch).I;
                rd.deg = r.dev.power ? 1 : 0;
                if (r.dev.power) rd.a = add_(obs_of(r.a));
            } else if (r.dev.law == L::Waveform && dyn_) {
                // its value is a row of the exosystem (exo_current_row)
                rd.wave = r.dev.branch;
                rd.deg = r.dev.power ? 2 : 1;
                if (r.dev.power) rd.b = add_(obs_of(r.a));
            }   // else: a capacitor's companion, a Newton law (deg −1)
            readings_.push_back(rd);
        }
        for (const auto& rec : feed.recorders()) {
            base_.push_back(probes_.size());
            for (Size p = 0; p < rec.n_probes(); ++p) {
                const auto& pr = rec.probes()[p];
                const auto at = rec.atom_readings(p);
                probes_.push_back({std::vector<ir::Expr::Instr>(pr.program().begin(),
                                                                pr.program().end()),
                                   std::vector<Size>(at.begin(), at.end()), pr.text()});
            }
        }
        stamp_.assign(probes_.size(), 0);
        ok_.assign(probes_.size(), 0);
        full_.assign(probes_.size(), {});
        pwhy_.assign(probes_.size(), nullptr);
    }

    /// The accepted step [t0, t1] of mode m from the reduced state x0 (the
    /// scheduler's start of it: the last step's end or an event's right
    /// limit) to x1 (its end).
    void begin(Real t0, Real t1, const Vector& x0, const Vector& x1, const MaskT& m) {
        t0_ = t0;
        t1_ = t1;
        if (dyn_) {   // (x, u): the exosystem's state at both ends
            ad_.exo_state(t0, u0_, ramp_);
            ad_.exo_advance(t1, t1 - t0, ramp_, u0_, u1_);
            x0_.resize(x0.size() + u0_.size());
            x0_ << x0, u0_;
            x1a_.resize(x1.size() + u1_.size());
            x1a_ << x1, u1_;
            x1_ = &x1a_;
        } else {
            x0_ = x0;
            x1_ = &x1;
        }
        m_ = m;
        step_ok_ = -1;
        sm_ = nullptr;
        ++step_;
        active_ = true;
    }
    void end() noexcept {
        active_ = false;
        x1_ = nullptr;
    }

    bool piece(Size rec, Size p, Real ta, Real tb, Real /*ya*/, Real /*yb*/, Real lo, Real hi,
               Real* out) noexcept override {
        try {
            return piece_(rec, p, ta, tb, lo, hi, out);
        } catch (const std::exception&) {
            return line_("the closed form could not be built for this mode");
        }
    }

    /// The interior extremes of a closed piece (SegmentMode::extremum): every run (an
    /// exact step can span a resonant swing with or without the output rule).
    bool extrema(Size rec, Size p, Real lo, Real hi, Real* out) noexcept override {
        if (sm_ == nullptr) return false;
        const std::size_t g = base_.at(rec) + p;
        bool ok = false;
        try {
            ok = ok_[g] && stamp_[g] == step_ && sm_->extremum(g, lo - t0_, hi - lo, out);
        } catch (const std::exception&) {
            ok = false;
        }
        if (!ok) {   // the step ends stay the piece's min / max: counted, never silent
            ++n_ext_ends_;
            return false;
        }
        ++n_ext_closed_;
        if (!std::isnan(out[1])) out[1] += lo;
        if (!std::isnan(out[3])) out[3] += lo;
        return true;
    }
    /// Pieces whose interior extremes are the closed form's / only the step ends'.
    [[nodiscard]] Size n_extrema_closed() const noexcept { return n_ext_closed_; }
    [[nodiscard]] Size n_extrema_ends() const noexcept { return n_ext_ends_; }

    [[nodiscard]] Size n_closed() const noexcept { return n_closed_; }
    [[nodiscard]] Size n_line() const noexcept { return n_line_; }
    [[nodiscard]] const std::string& why() const noexcept { return why_; }

private:
    // the step's closed-form end against the engine's, energy norm (the
    // propagators agree to u·κ; a numeric or corrected step is far off)
    static constexpr Real kEndGap = Real{1e-9};

    struct Reading {
        int deg = -1;
        std::size_t a = 0, b = 0;   // observables (deg 1: a; deg 2: a × b)
        Real c = 1;                 // deg 0: the value; deg ≤ 1: a's factor
        Index wave = -1;            // a waveform current source: its value replaces a
    };
    struct ProbeProg {
        std::vector<ir::Expr::Instr> prog;
        std::vector<Size> atoms;   // their readings
        std::string text;
    };

    AdapterT& ad_;
    bool dyn_ = false;   // time-varying sources: the state is (x, u)
    bool ramp_ = false;  // this step's PWL sources have a slope (the modes differ)
    std::string off_;
    std::vector<PeriodObservable> obs_;
    std::vector<Reading> readings_;
    std::vector<ProbeProg> probes_;
    std::vector<Size> base_;
    std::map<std::pair<MaskT, bool>, std::unique_ptr<SegmentMode>> modes_;
    SegmentMode* sm_ = nullptr;
    Real t0_ = 0, t1_ = 0;
    Vector x0_, u0_, u1_, x1a_;
    const Vector* x1_ = nullptr;
    int step_ok_ = -1;   // the step's end check: −1 not yet made
    MaskT m_{0};
    std::size_t step_ = 0;
    bool active_ = false;
    std::vector<std::size_t> stamp_;
    std::vector<char> ok_;
    std::vector<std::array<Real, 4>> full_;
    std::vector<const char*> pwhy_;
    Size n_closed_ = 0, n_line_ = 0, n_ext_closed_ = 0, n_ext_ends_ = 0;
    std::string why_;

    std::size_t add_(PeriodObservable o) {
        obs_.push_back(std::move(o));
        return obs_.size() - 1;
    }

    bool line_(const std::string& why) noexcept {
        ++n_line_;
        if (why_.empty()) why_ = why;
        return false;
    }

    SegmentMode& mode_() {
        if (sm_ != nullptr) return *sm_;
        const std::pair<MaskT, bool> key{m_, ramp_};
        auto it = modes_.find(key);
        if (it == modes_.end()) {
            struct Restore {   // the engine's mask, even if the build throws
                AdapterT& ad;
                MaskT keep;
                ~Restore() { ad.set_mask(keep); }
            } restore{ad_, ad_.current_mask()};
            auto e = dyn_ ? seg::make_exo_mode(ad_, m_, obs_, ramp_)
                          : detail::make_period_mode(ad_, m_, obs_, true);
            const Index n1 = e.n + 1;
            std::vector<SegForm> rf(readings_.size());
            std::vector<char> rg(readings_.size(), 0);   // reads a gauge island's potential
            for (std::size_t j = 0; j < readings_.size(); ++j) {
                const auto& rd = readings_[j];
                const auto row = [&](std::size_t o) -> Vector {
                    return e.C.row(static_cast<Index>(o)).transpose();
                };
                const auto pinned = [&](std::size_t o) {
                    return rd.deg >= 1 && o < e.gauge.size() && e.gauge[o] != 0;
                };
                // a waveform's value replaces a (deg 2: b is its voltage)
                if ((rd.wave < 0 && pinned(rd.a)) || (rd.deg == 2 && pinned(rd.b))) {
                    rg[j] = 1;   // no closed form: the recorder's line of the centred samples
                    continue;
                }
                if (rd.wave >= 0) {   // (0 on x, the source's row over (u, 1))
                    const Vector w = ad_.exo_current_row(rd.wave, ramp_);
                    if (w.size() == 0 || w.size() > n1) continue;
                    Vector l = Vector::Zero(n1);
                    l.tail(w.size()) = w;
                    rf[j] = rd.deg == 1 ? seg::linear(std::move(l))
                                        : seg::product(seg::linear(row(rd.b)), seg::linear(std::move(l)));
                } else if (rd.deg == 0) rf[j] = seg::constant(n1, rd.c);
                else if (rd.deg == 1) rf[j] = seg::linear(rd.c * row(rd.a));
                else if (rd.deg == 2) rf[j] = seg::product(seg::linear(row(rd.a)), seg::linear(row(rd.b)));
            }
            std::vector<SegForm> forms;
            forms.reserve(probes_.size());
            std::vector<SegForm> at;
            std::vector<char> pg(probes_.size(), 0);
            for (std::size_t g = 0; g < probes_.size(); ++g) {
                const auto& pp = probes_[g];
                at.clear();
                for (const Size j : pp.atoms) {
                    at.push_back(j < rf.size() ? rf[j] : SegForm{});
                    if (j < rg.size() && rg[j] != 0) pg[g] = 1;
                }
                forms.push_back(seg::compose(pp.prog, at, n1));
            }
            const Index nx = dyn_ ? e.n - ad_.exo_size(ramp_) : Index{-1};
            it = modes_.emplace(key, std::make_unique<SegmentMode>(std::move(e), forms, nx)).first;
            it->second->gauge_probe = std::move(pg);
        }
        sm_ = it->second.get();
        if (x0_.size() != sm_->n()) throw std::runtime_error("state size");
        sm_->start(x0_);
        return *sm_;
    }

    bool piece_(Size rec, Size p, Real ta, Real tb, Real lo, Real hi, Real* out) {
        if (!off_.empty()) return line_(off_);
        if (!active_ || ta != t0_ || tb != t1_) {
            return line_("a recorder piece that is not one accepted step of the engine");
        }
        const std::size_t g = base_.at(rec) + p;
        SegmentMode& sm = mode_();
        if (step_ok_ < 0) {   // the step is its mode's closed form: its end is the engine's
            step_ok_ = x1_ != nullptr && sm.end_gap(t1_ - t0_, *x1_) <= kEndGap ? 1 : 0;
        }
        if (step_ok_ == 0) {
            return line_("a step whose end is not its mode's closed form (a numeric step or "
                         "a corrected state)");
        }
        if (stamp_[g] != step_) {
            stamp_[g] = step_;
            Real mag[2];
            const char* why = nullptr;
            ok_[g] = sm.integrate(g, Real{0}, t1_ - t0_, full_[g].data(), mag, &why) ? 1 : 0;
            pwhy_[g] = why;
        }
        if (g < sm.gauge_probe.size() && sm.gauge_probe[g] != 0) {
            return line_(std::string("probe '") + probes_[g].text + "': it reads the potential "
                         "of a gauge island (DECISIONS F16), whose closed form is not built");
        }
        if (!ok_[g]) {
            return line_(std::string("probe '") + probes_[g].text + "': " +
                         (pwhy_[g] != nullptr ? pwhy_[g] : "no closed form"));
        }
        if (lo == ta && hi == tb) {
            for (int k = 0; k < 4; ++k) out[k] = full_[g][static_cast<std::size_t>(k)];
        } else {
            Real mag[2];
            const char* why = nullptr;
            if (!sm.integrate(g, lo - ta, hi - lo, out, mag, &why)) {
                return line_(std::string("probe '") + probes_[g].text + "': " + why);
            }
        }
        if (std::isnan(out[1])) {   // ∫y closed, ∫y² the recorder's line: counted
            line_(std::string("probe '") + probes_[g].text + "': " + SegmentMode::kNoFourth);
            return true;
        }
        ++n_closed_;
        return true;
    }
};

}  // namespace pulsim::dsed
