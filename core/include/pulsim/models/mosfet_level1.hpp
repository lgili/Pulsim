#pragma once

// =============================================================================
// Pulsim — Layer 2 V13: MOSFET Shichman-Hodges Level 1
// =============================================================================
//
// 3-terminal MOSFET, Shichman-Hodges level 1 in its source/drain-
// symmetric form, smoothed so that it is passive:
//
//   i_D = K·[ s(V_GS − V_T)² − s(V_GD − V_T)² ]·(1 + λ·|V_DS|)
//   s(x) = ln(1 + e^{κx})/κ           (softplus; s(x) → max(x, 0))
//
// With max(x, 0) in place of s this IS the classic law: cutoff 0,
// triode K·(2·V_OV·V_DS − V_DS²), saturation K·V_OV², times
// (1 + λ·V_DS), and its mirror for V_DS < 0 (the terminals swap
// roles: the overdrive is then measured from the drain,
// V_GD − V_T = V_OV − V_DS — synchronous rectification, false
// turn-on with the drain pulled below the gate).
//
//   V_OV = V_GS − V_T, K = (μ·C_ox/2)·(W/L) [A/V²], V_T [V],
//   λ ≥ 0 channel-length modulation [1/V], κ > 0 [1/V] sharpness
//   (s'(x) = σ(κx), the logistic of the old cutoff blend).
//
// PASSIVE AND MONOTONE (fix/core-level1-mosfet-passive). s is
// strictly increasing and ≥ 0, and V_GS − V_T − (V_GD − V_T) = V_DS,
// so s(V_GS − V_T) − s(V_GD − V_T) has the sign of V_DS and the
// bracket s² − s² = (s_a − s_u)(s_a + s_u) does too: i·V_DS ≥ 0
// for every (V_GS, V_DS) when λ ≥ 0, with equality only at V_DS = 0
// (and, in floating point, where both softplus values underflow).
// ∂i/∂V_DS = K·[2·s(u)·σ(κu)·(1+λ|d|) + λ·sgn(d)·(s_a² − s_u²)] ≥ 0
// (both terms ≥ 0). The sigmoid-blended triode polynomial it
// replaces was neither near threshold: −0.29 mW at V_OV = −0.20 V,
// V_DS = −0.21 V and a slope of −0.040 S (K = 1.43, κ = 15).
//
// SMOOTH. s is C^∞, so i is C^∞ away from V_DS = 0 and C¹ across
// it (the bracket vanishes there, so |V_DS|'s kink is multiplied by
// zero). The Jacobian is this body under forward AD (`current<AD>`).
// Every exp has a non-positive argument and expm1 one ≤ 30 (no
// overflow). Where s_u ≤ s_a/2 the bracket is s_a·s_a − s_u·s_u
// (no cancellation; every operation monotone, so i(V_DS) does not
// wobble by ulps where it is flat; at the switch to the other form it
// may step back by ~2 ulp). Elsewhere s_a − s_u is evaluated
// as log1p(σ(κu)·expm1(κd))/κ (exact identity) for κd ≤ 30, so it has
// no cancellation as V_DS → 0 and is exactly 0 at V_DS = 0.
//
// AGAINST THE IDEAL LAW. 0 ≤ s(x) − max(x, 0) ≤ ln2/κ, largest at
// x = 0; far from x = 0 it is ln(1 + e^{−κ|x|})/κ. So where both
// overdrives are ≫ 1/κ in size (fully on, triode or deep
// saturation) the current is the ideal law's to a relative error
// below 2·e^{−κ·m}, m the smaller of |V_GS − V_T| and |V_GD − V_T|
// (measured, κm ≥ 3; 1.5·e^{−κm} at worst on the grid), and
// it differs by at most 0.73·K/κ²·(1+λ|V_DS|) from the ideal law
// anywhere (at the saturation knee V_DS ≈ V_OV and at threshold).

#include "pulsim/ad/ad_scalar.hpp"
#include "pulsim/numeric/concepts.hpp"
#include "pulsim/numeric/logistic.hpp"
#include "pulsim/numeric/types.hpp"
#include "pulsim/topology/graph.hpp"

#include <cmath>

namespace pulsim::models {

struct MosfetLevel1 {
    struct Params {
        Real K      = Real{1e-3};   // [A/V²] transconductance
        Real V_T    = Real{2.0};    // [V] threshold
        Real lambda = Real{0.02};   // [1/V] channel-length mod
        Real kappa  = Real{15.0};   // [1/V] softplus sharpness
    };

    static constexpr topology::BranchKind kind =
        topology::BranchKind::Nonlinear;
    static constexpr Size num_terminals = 3;  // drain, source, gate
    static constexpr bool is_linear = false;

    /// Current from drain → source. Terminal ordering:
    ///   v[0] = V(drain), v[1] = V(source), v[2] = V(gate).
    ///
    /// Templated on FloatingPoint S — instantiates for `Real`
    /// (forward) and `ADRealN<3>` (Newton Jacobian).
    // `P`: the parameter struct, or a law's `Params<S>` with the same
    // member names (device/laws.hpp), so ∂i/∂p comes from this body too.
    template <numeric::FloatingPoint S, class P = Params>
    [[nodiscard]] static S current(
        const S* v, const P& p) noexcept {
        const S V_GS = v[2] - v[1];
        const S V_DS = v[0] - v[1];
        const S a = V_GS - p.V_T;   // overdrive over the source pin
        const S u = a - V_DS;       // over the drain pin, V_GD − V_T
        // the law is odd under the swap; evaluate it with d ≥ 0
        if (V_DS < S{0}) return -channel_<S>(u, a, S(-V_DS), p);
        return channel_<S>(a, u, V_DS, p);
    }

    /// K·[s(a)² − s(u)²]·(1 + λd) with d = a − u ≥ 0 given as the
    /// input V_DS itself (not a − u re-rounded).
    template <numeric::FloatingPoint S, class P>
    [[nodiscard]] static S channel_(const S& a, const S& u, const S& d, const P& p) noexcept {
        using std::expm1; using std::log1p;
        const S sa = softplus_<S>(a, p.kappa), su = softplus_<S>(u, p.kappa);
        const S clm = S{1} + p.lambda * d;
        // s(u) ≤ s(a)/2 (saturation, or d ≳ s(a)): s_a² − s_u² loses at most
        // a third of a digit, and each operation is monotone in V_DS, so the
        // flat saturation current does not wobble by ulps as d grows.
        if (su <= Real{0.5} * sa) return p.K * (sa * sa - su * su) * clm;
        // otherwise s_a − s_u = log1p(σ(κu)·expm1(κd))/κ, an identity with no
        // cancellation as d → 0; beyond κd = 30 the plain difference is well
        // conditioned (s_a − s_u ≥ d·σ(κu) ≥ d/2 there) and expm1 could overflow.
        const S kd = p.kappa * d;
        const S ds = kd > Real{30}
            ? S(sa - su)
            : S(log1p(numeric::logistic(S(p.kappa * u)) * expm1(kd)) / p.kappa);
        return p.K * ds * (sa + su) * clm;
    }

    /// s(x) = ln(1 + e^{κx})/κ with a non-positive exponent on both sides.
    template <numeric::FloatingPoint S, class Kp>
    [[nodiscard]] static S softplus_(const S& x, const Kp& kappa) noexcept {
        using std::exp; using std::log1p;
        const S z = kappa * x;
        if (z > Real{0}) return x + log1p(exp(S(-z))) / kappa;
        return log1p(exp(z)) / kappa;
    }

};

}  // namespace pulsim::models
