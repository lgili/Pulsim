#pragma once

// =============================================================================
// Pulsim — Layer 2 V14: IGBT Level 1 (nonlinear)
// =============================================================================
//
// 3-terminal IGBT model with linear-conduction physics:
//
//   I_C = α(V_GE) · (V_CE − V_CE_sat) / R_CE_sat
//
// where:
//   V_GE = V_gate − V_emitter        (gate-emitter)
//   V_CE = V_collector − V_emitter   (collector-emitter)
//   α(V_GE) = 1/(1 + exp(−κ·(V_GE − V_T)))   (cutoff sigmoid)
//
//   V_CE_sat = collector-emitter saturation voltage (the
//              "knee" — IGBT doesn't conduct until V_CE
//              exceeds this), typically 1–2.5 V
//   R_CE_sat = on-state slope resistance, typically 10–100 mΩ
//   V_T      = gate threshold voltage, typically 4–6 V
//   κ        = cutoff sigmoid sharpness, typical 5–20
//
// AN IGBT CANNOT CONDUCT IN REVERSE (v2.0, audit C.1). It is a
// minority-carrier device: there is no channel to run backwards
// the way a MOSFET's does, and the collector junction blocks. The
// law above does not know that — below the knee it simply goes
// negative, and it does so with the full on-state slope:
//
//     V_CE (V)     I_C (A), gate at 15 V, V_CE_sat = 1.5, R = 50 mΩ
//       -10          -230        <- 230 A backwards through a
//        -5          -130           device that physically blocks
//         0           -30        <- both terminals shorted, and it
//       1.5             0           still sources 30 A from nothing
//         5           +70        <- the only correct row
//
// This is not a corner case: freewheeling an inductive load is
// what the low-side device does every switching cycle in every
// voltage-source inverter, and the current belongs to the
// anti-parallel FWD. The header used to wave the region off as
// "in normal operation V_CE >> V_CE_sat during conduction" — but
// during freewheeling V_CE is NEGATIVE, which is precisely when
// the model is wrong.
//
// The clamp is a smooth max, so Newton keeps a continuous
// derivative, shifted so that it passes through the origin:
//
//     I_C = α(V_GE) · [s(V_CE − V_CE_sat) − s(−V_CE_sat)] / R_CE_sat
//     s(x) = (x + sqrt(x² + v_knee²)) / 2
//
// s is C^∞, strictly increasing and positive, tends to x for
// x >> v_knee and to 0 for x << −v_knee.
//
// PASSIVE (fix/core-level1-igbt-passive). The unshifted
// α·s(V_CE − V_CE_sat)/R was positive at every V_CE, so with the
// gate on it pushed 3.3e-4 A through V_CE = 0 and generated up to
// α·v_knee²/(4·R_CE_sat) = 0.50 mW for V_CE < 0 (defaults). Now
// f(V_CE) = s(V_CE − V_CE_sat) − s(−V_CE_sat) is strictly
// increasing with f(0) = 0, so f has the sign of V_CE:
// I_C·V_CE ≥ 0 for every (V_GE, V_CE), and ∂I_C/∂V_CE = α·s'/R > 0.
// It is evaluated as the exact identity
//     f = V_CE · (s(a) + s(b)) / (r(a) + r(b)),
//     a = V_CE − V_CE_sat, b = −V_CE_sat, r(x) = sqrt(x² + v_knee²)
// (s(a) − s(b) = ((a − b) + (r(a) − r(b)))/2 and
// r(a) − r(b) = (a − b)(a + b)/(r(a) + r(b))), whose second factor
// is a ratio of positive numbers, so the sign holds in floating
// point too and f(0) = 0 exactly; s(x < 0) is v_knee²/(2(r − x)),
// free of the cancellation in x + r. The Jacobian is this body under
// forward AD. AGAINST THE PREVIOUS LAW the current moved by the
// constant α·s(−V_CE_sat)/R_CE_sat at every V_CE, which for
// V_CE_sat > 0 is below α·v_knee²/(4·V_CE_sat·R_CE_sat):
// 3.3e-4 A at the defaults (1e-4 A at V_CE_sat = 2.5 V, R = 0.1 Ω).
//
// `v_knee` is set from the ACCURACY side, not the smoothing side.
// Widening it rounds the corner more but costs forward accuracy
// exactly where a lightly-loaded device sits — measured relative
// error on (V_CE − V_CE_sat) of the unshifted s (the shift lowers
// each by s(−V_CE_sat)/x):
//
//   v_knee    at 0.112 V    at 1.5 V    at 3.5 V    reverse floor
//    0.1       17 %         0.11 %      0.02 %       −3.3e-2 A
//    0.01      0.2 %        0.001 %     0.0002 %     −3.3e-4 A
//
// so 0.01 V blocks just as well (30 A of reverse conduction
// becomes a third of a milliamp of leakage) while leaving
// conduction alone. 0.1 V would have moved an existing 2.24 A
// operating point by 17 %, which is why it is not the default.
//
// CONSEQUENCE FOR EXISTING CIRCUITS. A circuit that was silently
// freewheeling through the IGBT now has no path for that current,
// and will fail to converge instead of reporting a wrong answer.
// That is the intended trade. Give the device its anti-parallel
// diode — `add_igbt_level1(..., with_fwd=true)` — which is what
// the real module has co-packaged.
//
// Physical behavior:
//   * V_GE < V_T:                   I_C ≈ 0 (cutoff)
//   * V_GE > V_T, V_CE < V_CE_sat:  I_C → 0 (blocking; the FWD
//                                            takes the current)
//   * V_GE > V_T, V_CE > V_CE_sat:  I_C = (V_CE−V_CE_sat)/R
//                                       (active conduction)
//
// Architecture: same as MosfetLevel1 — 3-terminal nonlinear
// device with collector/emitter/gate node references.
// `evaluate_current_and_jacobian` returns the 3-element AD
// gradient (∂I/∂V_collector, ∂I/∂V_emitter, ∂I/∂V_gate).

#include "pulsim/ad/ad_scalar.hpp"
#include "pulsim/numeric/concepts.hpp"
#include "pulsim/numeric/logistic.hpp"
#include "pulsim/numeric/types.hpp"
#include "pulsim/topology/graph.hpp"

#include <cmath>

namespace pulsim::models {

struct IgbtLevel1 {
    struct Params {
        Real V_CE_sat = Real{1.5};   // [V] saturation voltage
        Real R_CE_sat = Real{0.05};  // [Ω] on-state slope R
        Real V_T      = Real{5.0};   // [V] gate threshold
        Real kappa    = Real{10.0};  // [1/V] sigmoid sharpness
        /// [V] width of the collector knee. Rounds the corner at
        /// V_CE = V_CE_sat; below it the device blocks, leaking at
        /// most α·s(−V_CE_sat)/R_CE_sat in reverse (below
        /// α·v_knee²/(4·V_CE_sat·R_CE_sat) for V_CE_sat > 0). It must
        /// stay positive.
        Real v_knee   = Real{0.01};

        // ---- Turn-off tail (v2.0, audit C.1) ----------------
        //
        // An IGBT is a PNP transistor driven by a MOSFET. When
        // the gate goes below threshold the MOS channel cuts off
        // in nanoseconds, but the minority carriers stored in the
        // n- drift region can only RECOMBINE — a tail current
        // that keeps flowing with the full rail already across
        // the device. It is 40-70 % of an IGBT's turn-off energy.
        //
        // Measured on this model before the tail existed
        // (600 V, 100 A, clamped inductive turn-off): I_C went
        // from 102 A to EXACTLY 0.00000 A within one step, and
        // E_off came out 44 uJ against a datasheet 5-15 mJ —
        // understated by more than two orders of magnitude.
        //
        // WHY THESE DEFAULT TO OFF, unlike the MOSFET's body
        // diode. Every vertical power MOSFET has a body diode and
        // it behaves much the same way in all of them, so
        // defaulting it ON is defaulting to the physics. An IGBT
        // tail is not like that: NPT, PT, trench and field-stop
        // parts differ by orders of magnitude in both magnitude
        // and time constant, so any default here would be a
        // FABRICATED number appearing in the user's loss report.
        // Zero is honest — no tail modelled — and the datasheet
        // gives both numbers directly.

        /// Tail time constant [s], the effective carrier
        /// lifetime. Typical 0.1-10 us. 0 disables the tail.
        Real tau_tail = Real{0};
        /// Fraction of the on-state current that continues as
        /// tail after the channel cuts off, in [0, 1). This is
        /// I_tail(0+)/I_C, read straight off a datasheet
        /// turn-off waveform.
        Real k_tail   = Real{0};
    };

    static constexpr topology::BranchKind kind =
        topology::BranchKind::Nonlinear;
    static constexpr Size num_terminals = 3;  // collector, emitter, gate
    static constexpr bool is_linear = false;

    /// Collector current. Terminal ordering:
    ///   v[0] = V(collector)
    ///   v[1] = V(emitter)
    ///   v[2] = V(gate)
    /// The device's STEADY-STATE law: what `current` returns
    /// when nothing is changing. The tail stamp drives its charge
    /// state from this, so the two can never disagree about the
    /// DC curve.
    // `P`: the parameter struct, or a law's `Params<S>` with the same
    // member names (device/laws.hpp), so ∂i/∂p comes from this body too.
    template <numeric::FloatingPoint S, class P = Params>
    [[nodiscard]] static S steady_state_current(
        const S* v, const P& p) noexcept {
        using std::exp;
        // Branch voltages.
        const S V_GE = v[2] - v[1];
        const S V_CE = v[0] - v[1];

        // Cutoff sigmoid: α=0 below threshold, α=1 above.
        const S alpha_on =
            numeric::logistic(S{p.kappa * (V_GE - p.V_T)});

        // Linear conduction above the knee, blocking below it:
        // [s(a) − s(b)]/R with s(x) = (x + r(x))/2, written as the
        // identity V_CE·(s(a) + s(b))/(r(a) + r(b)) — see the header
        // (passive in floating point; no cancellation).
        using std::sqrt;
        const S a = V_CE - p.V_CE_sat;
        const S b = S{0} - p.V_CE_sat;
        const S eps2 = S{p.v_knee * p.v_knee};
        const S ra = sqrt(a * a + eps2), rb = sqrt(b * b + eps2);
        const S den = ra + rb;
        // den = 0 only at V_CE = V_CE_sat = 0 with v_knee² underflowed
        // (v_knee < 1.5e-162), where the current is 0, not 0/0.
        if (!(den > Real{0})) return S{0} * V_CE;
        const S i_on = V_CE * (half_sum_<S>(a, ra, eps2)
                               + half_sum_<S>(b, rb, eps2))
                       / (den * p.R_CE_sat);

        return alpha_on * i_on;
    }

    /// Instantaneous collector current with NO tail state — the
    /// steady-state law. A circuit whose IGBTs have `tau_tail`
    /// set is stamped by `refresh_igbt_tails` instead, which
    /// carries the stored charge; this stays the law for every
    /// IGBT without one, and is what that stamp reduces to when
    /// the charge is in equilibrium.
    template <numeric::FloatingPoint S, class P = Params>
    [[nodiscard]] static S current(
        const S* v, const P& p) noexcept {
        return steady_state_current<S>(v, p);
    }

    /// s(x) = (x + r)/2 with r = sqrt(x² + ε²); below 0 as
    /// ε²/(2(r − x)), the same number without the cancellation.
    template <numeric::FloatingPoint S>
    [[nodiscard]] static S half_sum_(const S& x, const S& r,
                                     const S& eps2) noexcept {
        if (x >= Real{0}) return (x + r) / Real{2};
        return eps2 / (Real{2} * (r - x));
    }

    /// True when this IGBT carries a turn-off tail.
    [[nodiscard]] static bool has_tail(const Params& p) noexcept {
        return p.tau_tail > Real{0} && p.k_tail > Real{0};
    }
};

}  // namespace pulsim::models
