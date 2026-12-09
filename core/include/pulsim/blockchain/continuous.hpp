// SPDX-License-Identifier: MIT
//
// Pulsim — Continuous-rate control subgraph (add-compiled-control-graph Task 7)
//
// Compiles blocks in a Continuous rate group into one implicit residual
//   d/dt x_c - f_c(x_c, y_probe) = 0,   u_out - h(x_c, y_probe) = 0
// evaluated on a templated scalar (double or forward-mode AD DynAd), yielding
// exact Jacobians (∂f_c/∂x_c, ∂f_c/∂y, ∂h/∂x_c, ∂h/∂y) and exact affine
// linearizations per piecewise-affine / comparator region for both MNA
// (trbdf2 / pwl) and the exact propagator (dsed).

#pragma once

#include "pulsim/blockchain/block_laws.h"
#include "pulsim/device/device.hpp"
#include "pulsim/numeric/dense.hpp"
#include "pulsim/numeric/types.hpp"
#include "pulsim/solver/unsupported.hpp"
#include "pulsim/sparse/matrix.hpp"

#include <Eigen/LU>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace pulsim::blockchain {

// =============================================================================
// DynAd — forward-mode dynamic AD scalar (arbitrary N = n_xc + n_y)
// =============================================================================

/// The Newton solve of a continuous subgraph's states failed: the step that
/// asked for it is rejected (its own solve) or, on a committed step's re-solve,
/// the run aborts naming it.
struct ContinuousSolveError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

/// Test-only fault injection (pulsim._pulsim._continuous_solve_fault): h_above > 0 makes every
/// BDF2-stage re-solve outside the circuit's Newton (no Jacobian to stamp: the error estimate's,
/// the commit's) on this thread over a step longer than h_above that ends by t_until fail, as a
/// re-solve that starts from another guess than the converged Newton's and does not converge.
inline thread_local Real continuous_solve_fail_h_above = 0;
inline thread_local Real continuous_solve_fail_t_until = 0;

struct DynAd {
    Real val = Real{0};
    std::vector<Real> d;

    DynAd() = default;
    DynAd(Real v) : val(v) {}
    DynAd(Real v, std::size_t n) : val(v), d(n, Real{0}) {}
    DynAd(Real v, std::vector<Real> derivs) : val(v), d(std::move(derivs)) {}

    static DynAd seed(Real v, std::size_t idx, std::size_t n) {
        DynAd r(v, n);
        if (idx < n) r.d[idx] = Real{1};
        return r;
    }

    [[nodiscard]] Real value() const noexcept { return val; }
    [[nodiscard]] Real deriv(std::size_t i) const noexcept {
        return i < d.size() ? d[i] : Real{0};
    }

    friend DynAd operator+(const DynAd& a, const DynAd& b) {
        const std::size_t n = std::max(a.d.size(), b.d.size());
        DynAd r(a.val + b.val, n);
        for (std::size_t i = 0; i < n; ++i) r.d[i] = a.deriv(i) + b.deriv(i);
        return r;
    }
    friend DynAd operator+(const DynAd& a, Real b) {
        DynAd r = a;
        r.val += b;
        return r;
    }
    friend DynAd operator+(Real a, const DynAd& b) { return b + a; }

    friend DynAd operator-(const DynAd& a, const DynAd& b) {
        const std::size_t n = std::max(a.d.size(), b.d.size());
        DynAd r(a.val - b.val, n);
        for (std::size_t i = 0; i < n; ++i) r.d[i] = a.deriv(i) - b.deriv(i);
        return r;
    }
    friend DynAd operator-(const DynAd& a, Real b) {
        DynAd r = a;
        r.val -= b;
        return r;
    }
    friend DynAd operator-(Real a, const DynAd& b) {
        DynAd r(a - b.val, b.d.size());
        for (std::size_t i = 0; i < b.d.size(); ++i) r.d[i] = -b.d[i];
        return r;
    }
    friend DynAd operator-(const DynAd& a) {
        DynAd r(-a.val, a.d.size());
        for (std::size_t i = 0; i < a.d.size(); ++i) r.d[i] = -a.d[i];
        return r;
    }

    friend DynAd operator*(const DynAd& a, const DynAd& b) {
        const std::size_t n = std::max(a.d.size(), b.d.size());
        DynAd r(a.val * b.val, n);
        for (std::size_t i = 0; i < n; ++i) {
            r.d[i] = b.val * a.deriv(i) + a.val * b.deriv(i);
        }
        return r;
    }
    friend DynAd operator*(const DynAd& a, Real b) {
        DynAd r(a.val * b, a.d.size());
        for (std::size_t i = 0; i < a.d.size(); ++i) r.d[i] = a.d[i] * b;
        return r;
    }
    friend DynAd operator*(Real a, const DynAd& b) { return b * a; }

    friend DynAd operator/(const DynAd& a, const DynAd& b) {
        const std::size_t n = std::max(a.d.size(), b.d.size());
        const Real inv = Real{1} / b.val;
        const Real inv2 = inv * inv;
        DynAd r(a.val * inv, n);
        for (std::size_t i = 0; i < n; ++i) {
            r.d[i] = (b.val * a.deriv(i) - a.val * b.deriv(i)) * inv2;
        }
        return r;
    }
    friend DynAd operator/(const DynAd& a, Real b) {
        const Real inv = Real{1} / b;
        return a * inv;
    }
    friend DynAd operator/(Real a, const DynAd& b) {
        const Real inv = Real{1} / b.val;
        const Real f = -a * inv * inv;
        DynAd r(a * inv, b.d.size());
        for (std::size_t i = 0; i < b.d.size(); ++i) r.d[i] = f * b.d[i];
        return r;
    }

    DynAd& operator+=(const DynAd& o) { return *this = *this + o; }
    DynAd& operator-=(const DynAd& o) { return *this = *this - o; }
    DynAd& operator*=(const DynAd& o) { return *this = *this * o; }
    DynAd& operator/=(const DynAd& o) { return *this = *this / o; }
    DynAd& operator+=(Real o) { val += o; return *this; }
    DynAd& operator-=(Real o) { val -= o; return *this; }
    DynAd& operator*=(Real o) { return *this = *this * o; }
    DynAd& operator/=(Real o) { return *this = *this / o; }

    friend bool operator==(const DynAd& a, const DynAd& b) noexcept { return a.val == b.val; }
    friend bool operator!=(const DynAd& a, const DynAd& b) noexcept { return a.val != b.val; }
    friend bool operator<(const DynAd& a, const DynAd& b) noexcept { return a.val < b.val; }
    friend bool operator<=(const DynAd& a, const DynAd& b) noexcept { return a.val <= b.val; }
    friend bool operator>(const DynAd& a, const DynAd& b) noexcept { return a.val > b.val; }
    friend bool operator>=(const DynAd& a, const DynAd& b) noexcept { return a.val >= b.val; }

    friend bool operator==(const DynAd& a, Real b) noexcept { return a.val == b; }
    friend bool operator!=(const DynAd& a, Real b) noexcept { return a.val != b; }
    friend bool operator<(const DynAd& a, Real b) noexcept { return a.val < b; }
    friend bool operator<=(const DynAd& a, Real b) noexcept { return a.val <= b; }
    friend bool operator>(const DynAd& a, Real b) noexcept { return a.val > b; }
    friend bool operator>=(const DynAd& a, Real b) noexcept { return a.val >= b; }
    friend bool operator==(Real a, const DynAd& b) noexcept { return a == b.val; }
    friend bool operator!=(Real a, const DynAd& b) noexcept { return a != b.val; }
    friend bool operator<(Real a, const DynAd& b) noexcept { return a < b.val; }
    friend bool operator<=(Real a, const DynAd& b) noexcept { return a <= b.val; }
    friend bool operator>(Real a, const DynAd& b) noexcept { return a > b.val; }
    friend bool operator>=(Real a, const DynAd& b) noexcept { return a >= b.val; }
};

inline DynAd sqrt(const DynAd& x) {
    const Real s = std::sqrt(x.val);
    const Real g = s > Real{0} ? Real{0.5} / s : Real{0};
    DynAd r(s, x.d.size());
    for (std::size_t i = 0; i < x.d.size(); ++i) r.d[i] = g * x.d[i];
    return r;
}

inline DynAd fabs(const DynAd& x) {
    const Real s = x.val >= Real{0} ? Real{1} : Real{-1};
    DynAd r(std::fabs(x.val), x.d.size());
    for (std::size_t i = 0; i < x.d.size(); ++i) r.d[i] = s * x.d[i];
    return r;
}

inline DynAd sin(const DynAd& x) {
    const Real c = std::cos(x.val);
    DynAd r(std::sin(x.val), x.d.size());
    for (std::size_t i = 0; i < x.d.size(); ++i) r.d[i] = c * x.d[i];
    return r;
}

inline DynAd cos(const DynAd& x) {
    const Real s = -std::sin(x.val);
    DynAd r(std::cos(x.val), x.d.size());
    for (std::size_t i = 0; i < x.d.size(); ++i) r.d[i] = s * x.d[i];
    return r;
}

// =============================================================================
// Continuous block descriptor (attached to BlockChain::Block)
// =============================================================================

struct ContinuousInput {
    enum class Kind : std::uint8_t { Const, Channel, Node, Time, Dt };
    Kind kind = Kind::Const;
    Real const_value = Real{0};
    Index node_idx = -1;
    Index slot = -1;
};

enum class ContinuousBlockKind : std::uint8_t {
    UnsupportedDiscrete,
    Gain,
    Subtract,
    Sum,
    SignalDemux,
    Math,
    Clarke,
    InverseClarke,
    Park,
    InversePark,
    SVM,
    SignalMux,
    Limiter,
    OpAmp,
    LookupTable1D,
    PIController,
    Integrator,
    FirstOrderLowPass,
    PIDController,
    Comparator,
};

struct ContinuousBlockDesc {
    ContinuousBlockKind kind = ContinuousBlockKind::UnsupportedDiscrete;
    std::string kind_name;
    std::vector<ContinuousInput> inputs;
    std::vector<Index> outputs;
    // Scalar parameters (meaning depends on kind)
    Real p0 = Real{0};   // Gain.k, PI/PID.Kp, Int.gain, LPF.tau, Lim.min, OpAmp.gain, Cmp.th, Math.op
    Real p1 = Real{0};   // PI/PID.Ki, Int.min, Lim.max, OpAmp.rail_min, Cmp.hyst, SVM.v_dc
    Real p2 = Real{0};   // PI/PID.output_min, Int.max, OpAmp.rail_max, Cmp.out_hi
    Real p3 = Real{0};   // PI/PID.output_max, Cmp.out_lo
    Real p4 = Real{0};   // PI/PID.x0, Int.x0, LPF.x0
    Real p5 = Real{0};   // PID.Kd
    Real p6 = Real{0};   // PID.tau_d
    bool b0 = false;     // Cmp.init_state
    std::vector<Real> vec0;   // Sum.weights, Lookup.xs
    std::vector<Real> vec1;   // Lookup.ys

    [[nodiscard]] bool is_supported_continuous() const noexcept {
        if (kind == ContinuousBlockKind::UnsupportedDiscrete) return false;
        if (kind == ContinuousBlockKind::PIDController && p5 != Real{0} && !(p6 > Real{0})) {
            return false;   // discrete derivative_alpha has no continuous tau_d
        }
        return true;
    }

    [[nodiscard]] bool is_direct_feedthrough() const noexcept {
        switch (kind) {
        case ContinuousBlockKind::Integrator:
        case ContinuousBlockKind::Comparator:
            return false;
        case ContinuousBlockKind::FirstOrderLowPass:
            return !(p0 > Real{0});
        case ContinuousBlockKind::PIController:
            return p0 != Real{0};
        case ContinuousBlockKind::PIDController:
            return p0 != Real{0} || (p5 != Real{0} && p6 > Real{0});
        default:
            return true;
        }
    }

    [[nodiscard]] bool is_piecewise_linear() const noexcept {
        switch (kind) {
        case ContinuousBlockKind::Gain:
        case ContinuousBlockKind::Subtract:
        case ContinuousBlockKind::Sum:
        case ContinuousBlockKind::SignalDemux:
        case ContinuousBlockKind::Clarke:
        case ContinuousBlockKind::InverseClarke:
        case ContinuousBlockKind::Limiter:
        case ContinuousBlockKind::OpAmp:
        case ContinuousBlockKind::LookupTable1D:
        case ContinuousBlockKind::PIController:
        case ContinuousBlockKind::Integrator:
        case ContinuousBlockKind::FirstOrderLowPass:
        case ContinuousBlockKind::PIDController:
        case ContinuousBlockKind::Comparator:
            return true;
        case ContinuousBlockKind::Math: {
            const int op = static_cast<int>(p0);
            return op == 0 || op == 1 || op == 5;   // add, sub, neg
        }
        default:
            return false;
        }
    }
};

// =============================================================================
// PWA region codes
// =============================================================================
// Limiter / OpAmp: -1 (below min), 0 (linear), +1 (above max)
// LookupTable1D: -1 (x <= xs[0]), 0..n-2 (piece i), n-1 (x >= xs[n-1])
// PIController (bounded):
//   0 = linear (u_unc in [lo, hi], dx/dt = Ki * e)
//   1 = high hold (u_unc > hi, e >= 0 -> u = hi, dx/dt = 0)
//   2 = high free (u_unc > hi, e < 0 -> u = hi, dx/dt = Ki * e)
//   3 = low hold  (u_unc < lo, e <= 0 -> u = lo, dx/dt = 0)
//   4 = low free  (u_unc < lo, e > 0 -> u = lo, dx/dt = Ki * e)
//   5 = high slide (u_unc == hi, u = hi, dx/dt = -Kp * de/dt while Ki*e + Kp*de/dt > 0)
//   6 = low slide  (u_unc == lo, u = lo, dx/dt = -Kp * de/dt while Ki*e + Kp*de/dt < 0)
// Integrator (bounded):
//   0 = linear (x in [lo, hi], u = x, dx/dt = gain * in)
//   1 = high hold (x >= hi, gain*in >= 0 -> u = hi, dx/dt = 0)
//   2 = low hold  (x <= lo, gain*in <= 0 -> u = lo, dx/dt = 0)

struct ContinuousSubgraph {
    struct Probe {
        Index mna_idx = -1;
    };
    struct StateVar {
        Real x0 = Real{0};
        Real scale = Real{1};
        std::string name;
    };
    struct Sink {
        Index out_idx = -1;   // index into outputs_slots_
        Index mna_row = -1;
        Real gain = Real{0};
        Index slot = -1;
    };
    struct CmpEntry {
        Size node_pos = 0;    // index in compiled nodes_
        Index out_slot = -1;
        Real threshold = Real{0};
        Real hysteresis = Real{0};
        Real out_hi = Real{1};
        Real out_lo = Real{0};
        bool init_state = false;
        std::string name;
    };
    struct PwaEntry {
        Size node_pos = 0;    // index in compiled nodes_
        ContinuousBlockKind kind = ContinuousBlockKind::Limiter;
        Real lo = -std::numeric_limits<Real>::infinity();
        Real hi = std::numeric_limits<Real>::infinity();
        int n_knots = 0;
        std::string name;
    };
    struct CompiledNode {
        ContinuousBlockDesc desc;
        std::string name;
        Size orig_block_idx = 0;
        Index xc_idx = -1;    // primary ODE state (integrator / PI / LPF)
        Index xc2_idx = -1;   // optional 2nd state (PID filtered D)
        int cmp_idx = -1;     // index in cmps_
        int pwa_idx = -1;     // index in pwas_
        // Pre-resolved input mappings into node eval buffer:
        // source_kind: 0=const, 1=probe(yp), 2=ext_sig(slot), 3=cont_slot, 4=time, 5=zero
        struct InMap {
            int mode = 0;
            Index idx = -1;
            Real const_val = Real{0};
        };
        std::vector<InMap> in_maps;
        std::vector<Index> out_cont_idx;   // index into cont_slots_ (or -1)
    };

    struct GuardDescriptor {
        enum class Kind : std::uint8_t { Comparator, Pwa };
        Kind kind = Kind::Comparator;
        int owner_idx = -1;    // cmp_idx or pwa_idx
        int which = 0;         // guard slot within owner
        std::string name;
    };

    std::vector<Probe> probes;
    std::vector<StateVar> states;
    std::vector<Sink> sinks;
    std::vector<CmpEntry> cmps;
    std::vector<PwaEntry> pwas;
    std::vector<CompiledNode> nodes;
    std::vector<Index> cont_slot_ids;     // chain slot index for each continuous output slot
    std::vector<Index> sink_out_slots;    // unique chain slot ids driving sinks
    std::vector<std::pair<Index, Index>> sink_slot_to_out_idx; // slot -> index in sink_out_slots

    bool active = false;
    bool all_pwa = true;
    bool uses_time = false;
    std::string first_non_pwa_block;
    std::string first_non_pwa_kind;

    // Sparse nonzeros touched by continuous J_nl: (sink mna_row, probe mna_idx)
    struct JacEntry {
        Index row = -1;
        Index col = -1;
    };
    std::vector<JacEntry> jac_pattern;

    [[nodiscard]] Size n_states() const noexcept { return states.size(); }
    [[nodiscard]] Size n_probes() const noexcept { return probes.size(); }
    [[nodiscard]] Size n_sinks() const noexcept { return sinks.size(); }
    [[nodiscard]] Size n_outputs() const noexcept { return sink_out_slots.size(); }
    [[nodiscard]] Size n_cmps() const noexcept { return cmps.size(); }
    [[nodiscard]] Size n_pwas() const noexcept { return pwas.size(); }
    [[nodiscard]] bool has_comparators() const noexcept { return !cmps.empty(); }
    [[nodiscard]] bool has_events() const noexcept { return !cmps.empty() || !pwas.empty(); }

    [[nodiscard]] Index find_cont_slot(Index chain_slot) const noexcept {
        for (Size i = 0; i < cont_slot_ids.size(); ++i) {
            if (cont_slot_ids[i] == chain_slot) return static_cast<Index>(i);
        }
        return -1;
    }

    // -------------------------------------------------------------------------
    // Build discrete region snapshot defaults
    // -------------------------------------------------------------------------
    void default_mode(std::vector<int>& regions, std::vector<bool>& cmp_states) const {
        regions.assign(pwas.size(), 0);
        cmp_states.resize(cmps.size());
        for (Size i = 0; i < cmps.size(); ++i) cmp_states[i] = cmps[i].init_state;
    }

    // -------------------------------------------------------------------------
    // Guard enumeration for active (regions, cmp_states)
    //
    // Every guard g > 0 on admissible side; g < 0 triggers transition.
    // -------------------------------------------------------------------------
    [[nodiscard]] std::vector<GuardDescriptor> active_guards(
        const std::vector<int>& regions,
        const std::vector<bool>& cmp_states) const {
        std::vector<GuardDescriptor> out;
        for (Size i = 0; i < cmps.size(); ++i) {
            out.push_back({GuardDescriptor::Kind::Comparator, static_cast<int>(i),
                           cmp_states[i] ? 1 : 0, cmps[i].name});
        }
        for (Size i = 0; i < pwas.size(); ++i) {
            const auto& pw = pwas[i];
            const int reg = regions[i];
            const bool has_lo = std::isfinite(pw.lo);
            const bool has_hi = std::isfinite(pw.hi);
            switch (pw.kind) {
            case ContinuousBlockKind::Limiter:
            case ContinuousBlockKind::OpAmp:
                if (reg == 0) {
                    if (has_lo) out.push_back({GuardDescriptor::Kind::Pwa, static_cast<int>(i), 0, pw.name + "_lo"});
                    if (has_hi) out.push_back({GuardDescriptor::Kind::Pwa, static_cast<int>(i), 1, pw.name + "_hi"});
                } else if (reg < 0) {
                    if (has_lo) out.push_back({GuardDescriptor::Kind::Pwa, static_cast<int>(i), 2, pw.name + "_lo_exit"});
                } else {
                    if (has_hi) out.push_back({GuardDescriptor::Kind::Pwa, static_cast<int>(i), 3, pw.name + "_hi_exit"});
                }
                break;
            case ContinuousBlockKind::LookupTable1D:
                if (reg >= 0) out.push_back({GuardDescriptor::Kind::Pwa, static_cast<int>(i), 0, pw.name + "_lo"});
                if (reg < pw.n_knots - 1) out.push_back({GuardDescriptor::Kind::Pwa, static_cast<int>(i), 1, pw.name + "_hi"});
                break;
            case ContinuousBlockKind::PIController:
                if (reg == 0) {
                    if (has_lo) out.push_back({GuardDescriptor::Kind::Pwa, static_cast<int>(i), 0, pw.name + "_lo"});
                    if (has_hi) out.push_back({GuardDescriptor::Kind::Pwa, static_cast<int>(i), 1, pw.name + "_hi"});
                } else if (reg == 1 || reg == 2) {
                    out.push_back({GuardDescriptor::Kind::Pwa, static_cast<int>(i), 2, pw.name + "_hi_exit"});
                    out.push_back({GuardDescriptor::Kind::Pwa, static_cast<int>(i), 3, pw.name + "_aw"});
                } else if (reg == 3 || reg == 4) {
                    out.push_back({GuardDescriptor::Kind::Pwa, static_cast<int>(i), 4, pw.name + "_lo_exit"});
                    out.push_back({GuardDescriptor::Kind::Pwa, static_cast<int>(i), 5, pw.name + "_aw"});
                } else if (reg == 5) {
                    out.push_back({GuardDescriptor::Kind::Pwa, static_cast<int>(i), 6, pw.name + "_hi_slide_exit"});
                    out.push_back({GuardDescriptor::Kind::Pwa, static_cast<int>(i), 7, pw.name + "_hi_slide_aw"});
                } else {
                    out.push_back({GuardDescriptor::Kind::Pwa, static_cast<int>(i), 8, pw.name + "_lo_slide_exit"});
                    out.push_back({GuardDescriptor::Kind::Pwa, static_cast<int>(i), 9, pw.name + "_lo_slide_aw"});
                }
                break;
            case ContinuousBlockKind::Integrator:
                if (reg == 0) {
                    if (has_lo) out.push_back({GuardDescriptor::Kind::Pwa, static_cast<int>(i), 0, pw.name + "_lo"});
                    if (has_hi) out.push_back({GuardDescriptor::Kind::Pwa, static_cast<int>(i), 1, pw.name + "_hi"});
                } else if (reg > 0) {
                    out.push_back({GuardDescriptor::Kind::Pwa, static_cast<int>(i), 2, pw.name + "_hi_aw"});
                } else {
                    out.push_back({GuardDescriptor::Kind::Pwa, static_cast<int>(i), 3, pw.name + "_lo_aw"});
                }
                break;
            default:
                break;
            }
        }
        return out;
    }

    [[nodiscard]] bool has_sliding_pi(const std::vector<int>& regions) const noexcept {
        for (Size i = 0; i < pwas.size() && i < regions.size(); ++i) {
            if (pwas[i].kind == ContinuousBlockKind::PIController &&
                (regions[i] == 5 || regions[i] == 6)) {
                return true;
            }
        }
        return false;
    }

    [[nodiscard]] bool is_sliding_state(Size state_idx, const std::vector<int>& regions) const noexcept {
        for (Size i = 0; i < pwas.size() && i < regions.size(); ++i) {
            if (pwas[i].kind == ContinuousBlockKind::PIController &&
                (regions[i] == 5 || regions[i] == 6) &&
                nodes[pwas[i].node_pos].xc_idx == static_cast<Index>(state_idx)) {
                return true;
            }
        }
        return false;
    }

    // -------------------------------------------------------------------------
    // Templated forward evaluation of (f_c, h, all continuous slots, guards)
    // -------------------------------------------------------------------------
    template <class S>
    void eval(const S* xc,
              const S* yp,
              const std::vector<Real>& ext_sig,
              Real t,
              bool inline_pwa,
              const std::vector<int>& regions,
              const std::vector<bool>& cmp_states,
              std::vector<S>& fc_out,
              std::vector<S>& u_out,
              std::vector<S>& cont_vals_out,
              std::vector<Real>* guards_out = nullptr,
              const Real* xc_dot_ptr = nullptr,
              std::vector<bool>* is_slide_out = nullptr,
              std::vector<S>* slide_targets_out = nullptr,
              std::vector<std::tuple<Index, Real, Real, S>>* slide_errs_out = nullptr) const {
        const Size nx = states.size();
        const Size nc = cont_slot_ids.size();
        fc_out.assign(nx, S(Real{0}));
        cont_vals_out.assign(nc, S(Real{0}));
        if (guards_out) guards_out->clear();
        if (is_slide_out) is_slide_out->assign(nx, false);
        if (slide_targets_out) slide_targets_out->assign(nx, S(Real{0}));
        if (slide_errs_out) slide_errs_out->clear();

        auto read_in = [&](const CompiledNode::InMap& m) -> S {
            switch (m.mode) {
            case 0: return S(m.const_val);
            case 1: return yp[static_cast<Size>(m.idx)];
            case 2: return S(ext_sig[static_cast<Size>(m.idx)]);
            case 3: return cont_vals_out[static_cast<Size>(m.idx)];
            case 4: return S(t);
            default: return S(Real{0});
            }
        };
        auto val_of = [](const S& v) -> Real {
            if constexpr (std::is_same_v<S, Real>) return v;
            else return v.value();
        };
        auto put_out = [&](const CompiledNode& nd, std::size_t port, const S& v) {
            if (port < nd.out_cont_idx.size() && nd.out_cont_idx[port] >= 0) {
                cont_vals_out[static_cast<Size>(nd.out_cont_idx[port])] = v;
            }
        };

        // Hold per-PWA/CMP guard values indexed so active_guards order matches.
        std::vector<Real> cmp_guards(cmps.size(), Real{1});
        std::vector<std::vector<Real>> pwa_guards(pwas.size());

        // Pass 0: populate outputs of non-feedthrough state/comparator blocks
        // from (xc, cmp_states) BEFORE evaluating direct-feedthrough blocks
        // so closed continuous loops (e.g. Gain -> Subtract -> Integrator -> fb)
        // never read stale zeroed channel values.
        for (const auto& nd : nodes) {
            const auto& d = nd.desc;
            if (d.is_direct_feedthrough()) continue;
            switch (d.kind) {
            case ContinuousBlockKind::Integrator: {
                const S xi = xc[static_cast<Size>(nd.xc_idx)];
                if (inline_pwa || nd.pwa_idx < 0) {
                    put_out(nd, 0, pl_clamp(S(d.p1), S(d.p2), xi));
                } else {
                    const int reg = regions[static_cast<Size>(nd.pwa_idx)];
                    put_out(nd, 0, reg > 0 ? S(d.p2) : (reg < 0 ? S(d.p1) : xi));
                }
                break;
            }
            case ContinuousBlockKind::FirstOrderLowPass:
                put_out(nd, 0, xc[static_cast<Size>(nd.xc_idx)]);
                break;
            case ContinuousBlockKind::PIController: {
                const S xi = xc[static_cast<Size>(nd.xc_idx)];
                if (inline_pwa || nd.pwa_idx < 0) {
                    put_out(nd, 0, pl_clamp(S(d.p2), S(d.p3), xi));
                } else {
                    const int reg = regions[static_cast<Size>(nd.pwa_idx)];
                    if (reg == 0) put_out(nd, 0, xi);
                    else if (reg == 1 || reg == 2 || reg == 5) put_out(nd, 0, S(d.p3));
                    else put_out(nd, 0, S(d.p2));
                }
                break;
            }
            case ContinuousBlockKind::PIDController:
                put_out(nd, 0, pl_clamp(S(d.p2), S(d.p3), xc[static_cast<Size>(nd.xc_idx)]));
                break;
            case ContinuousBlockKind::Comparator: {
                const int ci = nd.cmp_idx;
                const bool st = ci >= 0 ? cmp_states[static_cast<Size>(ci)] : d.b0;
                put_out(nd, 0, S(st ? d.p2 : d.p3));
                break;
            }
            default:
                break;
            }
        }

        // Pass 1: direct-feedthrough blocks in topological order;
        // Pass 2: non-feedthrough derivatives/guards after all channels settle.
        for (int pass = 0; pass < 2; ++pass) {
        for (const auto& nd : nodes) {
            const auto& d = nd.desc;
            const bool is_ft = d.is_direct_feedthrough();
            if ((pass == 0 && !is_ft) || (pass == 1 && is_ft)) continue;
            switch (d.kind) {
            case ContinuousBlockKind::Gain: {
                put_out(nd, 0, pl_gain(S(d.p0), read_in(nd.in_maps[0])));
                break;
            }
            case ContinuousBlockKind::Subtract: {
                put_out(nd, 0, pl_subtract(read_in(nd.in_maps[0]), read_in(nd.in_maps[1])));
                break;
            }
            case ContinuousBlockKind::Sum: {
                S acc = S(Real{0});
                for (Size k = 0; k < nd.in_maps.size() && k < d.vec0.size(); ++k) {
                    acc = acc + S(d.vec0[k]) * read_in(nd.in_maps[k]);
                }
                put_out(nd, 0, acc);
                break;
            }
            case ContinuousBlockKind::SignalDemux: {
                const S v = read_in(nd.in_maps[0]);
                for (Size k = 0; k < nd.out_cont_idx.size(); ++k) {
                    put_out(nd, k, v);
                }
                break;
            }
            case ContinuousBlockKind::Math: {
                const S a = read_in(nd.in_maps[0]);
                const S b = nd.in_maps.size() > 1 ? read_in(nd.in_maps[1]) : S(Real{0});
                const int op = static_cast<int>(d.p0);
                S r = S(Real{0});
                switch (op) {
                case 0: r = a + b; break;
                case 1: r = a - b; break;
                case 2: r = a * b; break;
                case 3: r = val_of(b) != Real{0} ? a / b : S(Real{0}); break;
                case 4:
                    if constexpr (std::is_same_v<S, Real>) r = std::fabs(a);
                    else r = fabs(a);
                    break;
                case 5: r = -a; break;
                case 6:
                    if constexpr (std::is_same_v<S, Real>) r = val_of(a) >= Real{0} ? std::sqrt(a) : S(Real{0});
                    else r = val_of(a) >= Real{0} ? sqrt(a) : S(Real{0});
                    break;
                default: r = a * a; break;
                }
                put_out(nd, 0, r);
                break;
            }
            case ContinuousBlockKind::Clarke: {
                S al{}, be{}, ze{};
                pl_clarke(read_in(nd.in_maps[0]), read_in(nd.in_maps[1]),
                          read_in(nd.in_maps[2]), &al, &be, &ze);
                put_out(nd, 0, al);
                put_out(nd, 1, be);
                put_out(nd, 2, ze);
                break;
            }
            case ContinuousBlockKind::InverseClarke: {
                S a{}, b{}, c{};
                pl_inverse_clarke(read_in(nd.in_maps[0]), read_in(nd.in_maps[1]),
                                  read_in(nd.in_maps[2]), &a, &b, &c);
                put_out(nd, 0, a);
                put_out(nd, 1, b);
                put_out(nd, 2, c);
                break;
            }
            case ContinuousBlockKind::Park: {
                S dq_d{}, dq_q{};
                pl_park(read_in(nd.in_maps[0]), read_in(nd.in_maps[1]),
                        read_in(nd.in_maps[2]), &dq_d, &dq_q);
                put_out(nd, 0, dq_d);
                put_out(nd, 1, dq_q);
                break;
            }
            case ContinuousBlockKind::InversePark: {
                S al{}, be{};
                pl_inverse_park(read_in(nd.in_maps[0]), read_in(nd.in_maps[1]),
                                read_in(nd.in_maps[2]), &al, &be);
                put_out(nd, 0, al);
                put_out(nd, 1, be);
                break;
            }
            case ContinuousBlockKind::SVM: {
                S da{}, db{}, dc{};
                pl_svm(S(d.p1), read_in(nd.in_maps[0]), read_in(nd.in_maps[1]),
                       &da, &db, &dc);
                put_out(nd, 0, da);
                put_out(nd, 1, db);
                put_out(nd, 2, dc);
                break;
            }
            case ContinuousBlockKind::SignalMux: {
                const int n_sig = static_cast<int>(nd.in_maps.size()) - 1;
                const Real sel = val_of(read_in(nd.in_maps[0]));
                const int idx = n_sig > 0 ? pl_mux_index(n_sig, sel) : 0;
                put_out(nd, 0, n_sig > 0 ? read_in(nd.in_maps[1 + static_cast<Size>(idx)]) : S(Real{0}));
                break;
            }
            case ContinuousBlockKind::Limiter:
            case ContinuousBlockKind::OpAmp: {
                const S raw = d.kind == ContinuousBlockKind::Limiter
                    ? read_in(nd.in_maps[0])
                    : S(d.p0) * (read_in(nd.in_maps[0]) - read_in(nd.in_maps[1]));
                const Real lo = d.kind == ContinuousBlockKind::Limiter ? d.p0 : d.p1;
                const Real hi = d.kind == ContinuousBlockKind::Limiter ? d.p1 : d.p2;
                const Real rv = val_of(raw);
                if (inline_pwa || nd.pwa_idx < 0) {
                    put_out(nd, 0, pl_clamp(S(lo), S(hi), raw));
                } else {
                    const int reg = regions[static_cast<Size>(nd.pwa_idx)];
                    S y = raw;
                    auto& gv = pwa_guards[static_cast<Size>(nd.pwa_idx)];
                    if (reg == 0) {
                        y = raw;
                        if (std::isfinite(lo)) gv.push_back(rv - lo);
                        if (std::isfinite(hi)) gv.push_back(hi - rv);
                    } else if (reg < 0) {
                        y = S(lo);
                        if (std::isfinite(lo)) gv.push_back(lo - rv);
                    } else {
                        y = S(hi);
                        if (std::isfinite(hi)) gv.push_back(rv - hi);
                    }
                    put_out(nd, 0, y);
                }
                break;
            }
            case ContinuousBlockKind::LookupTable1D: {
                const S x = read_in(nd.in_maps[0]);
                const Real xv = val_of(x);
                const int n = static_cast<int>(d.vec0.size());
                if (n == 0) {
                    put_out(nd, 0, S(Real{0}));
                } else if (n == 1) {
                    put_out(nd, 0, S(d.vec1[0]));
                } else if (inline_pwa || nd.pwa_idx < 0) {
                    if (xv <= d.vec0.front()) {
                        put_out(nd, 0, S(d.vec1.front()));
                    } else if (xv >= d.vec0.back()) {
                        put_out(nd, 0, S(d.vec1.back()));
                    } else {
                        S y = S(d.vec1.back());
                        for (int i = 0; i + 1 < n; ++i) {
                            const auto ui = static_cast<Size>(i);
                            if (d.vec0[ui] <= xv && xv < d.vec0[ui + 1]) {
                                const Real slope = (d.vec1[ui + 1] - d.vec1[ui])
                                                   / (d.vec0[ui + 1] - d.vec0[ui]);
                                y = S(d.vec1[ui]) + S(slope) * (x - d.vec0[ui]);
                                break;
                            }
                        }
                        put_out(nd, 0, y);
                    }
                } else {
                    const int reg = regions[static_cast<Size>(nd.pwa_idx)];
                    auto& gv = pwa_guards[static_cast<Size>(nd.pwa_idx)];
                    S y;
                    if (reg < 0) {
                        y = S(d.vec1.front());
                        gv.push_back(d.vec0.front() - xv);
                    } else if (reg >= n - 1) {
                        y = S(d.vec1.back());
                        gv.push_back(xv - d.vec0.back());
                    } else {
                        const auto ui = static_cast<Size>(reg);
                        const Real slope = (d.vec1[ui + 1] - d.vec1[ui])
                                           / (d.vec0[ui + 1] - d.vec0[ui]);
                        y = S(d.vec1[ui]) + S(slope) * (x - d.vec0[ui]);
                        gv.push_back(xv - d.vec0[ui]);
                        gv.push_back(d.vec0[ui + 1] - xv);
                    }
                    put_out(nd, 0, y);
                }
                break;
            }
            case ContinuousBlockKind::FirstOrderLowPass: {
                const S u = read_in(nd.in_maps[0]);
                if (!(d.p0 > Real{0})) {
                    put_out(nd, 0, u);
                } else {
                    const S xi = xc[static_cast<Size>(nd.xc_idx)];
                    fc_out[static_cast<Size>(nd.xc_idx)] = (u - xi) / S(d.p0);
                    put_out(nd, 0, xi);
                }
                break;
            }
            case ContinuousBlockKind::Integrator: {
                const S u = read_in(nd.in_maps[0]);
                const S xi = xc[static_cast<Size>(nd.xc_idx)];
                const Real x_val = val_of(xi);
                const Real du_val = d.p0 * val_of(u);
                const Real lo = d.p1;
                const Real hi = d.p2;
                if (inline_pwa || nd.pwa_idx < 0) {
                    const bool hold_hi = std::isfinite(hi) && x_val >= hi && du_val > Real{0};
                    const bool hold_lo = std::isfinite(lo) && x_val <= lo && du_val < Real{0};
                    fc_out[static_cast<Size>(nd.xc_idx)] = (hold_hi || hold_lo) ? S(Real{0}) : S(d.p0) * u;
                    put_out(nd, 0, pl_clamp(S(lo), S(hi), xi));
                } else {
                    const int reg = regions[static_cast<Size>(nd.pwa_idx)];
                    auto& gv = pwa_guards[static_cast<Size>(nd.pwa_idx)];
                    if (reg == 0) {
                        fc_out[static_cast<Size>(nd.xc_idx)] = S(d.p0) * u;
                        put_out(nd, 0, xi);
                        if (std::isfinite(lo)) gv.push_back(x_val - lo);
                        if (std::isfinite(hi)) gv.push_back(hi - x_val);
                    } else if (reg > 0) {
                        fc_out[static_cast<Size>(nd.xc_idx)] = S(Real{0});
                        put_out(nd, 0, S(hi));
                        gv.push_back(du_val);
                    } else {
                        fc_out[static_cast<Size>(nd.xc_idx)] = S(Real{0});
                        put_out(nd, 0, S(lo));
                        gv.push_back(-du_val);
                    }
                }
                break;
            }
            case ContinuousBlockKind::PIController: {
                const S sp = read_in(nd.in_maps[0]);
                const S meas = read_in(nd.in_maps[1]);
                const S err = sp - meas;
                const S xi = xc[static_cast<Size>(nd.xc_idx)];
                const S u_unc = S(d.p0) * err + xi;
                const Real ev = val_of(err);
                const Real uv = val_of(u_unc);
                const Real lo = d.p2;
                const Real hi = d.p3;
                if (inline_pwa || nd.pwa_idx < 0) {
                    const bool hold_hi = std::isfinite(hi) && uv > hi && ev > Real{0};
                    const bool hold_lo = std::isfinite(lo) && uv < lo && ev < Real{0};
                    fc_out[static_cast<Size>(nd.xc_idx)] = (hold_hi || hold_lo) ? S(Real{0}) : S(d.p1) * err;
                    put_out(nd, 0, pl_clamp(S(lo), S(hi), u_unc));
                } else {
                    const int reg = regions[static_cast<Size>(nd.pwa_idx)];
                    auto& gv = pwa_guards[static_cast<Size>(nd.pwa_idx)];
                    if (reg == 0) {
                        fc_out[static_cast<Size>(nd.xc_idx)] = S(d.p1) * err;
                        put_out(nd, 0, u_unc);
                        if (std::isfinite(lo)) gv.push_back(uv - lo);
                        if (std::isfinite(hi)) gv.push_back(hi - uv);
                    } else if (reg == 1) {
                        fc_out[static_cast<Size>(nd.xc_idx)] = S(Real{0});
                        put_out(nd, 0, S(hi));
                        gv.push_back(uv - hi);
                        gv.push_back(ev);
                    } else if (reg == 2) {
                        fc_out[static_cast<Size>(nd.xc_idx)] = S(d.p1) * err;
                        put_out(nd, 0, S(hi));
                        gv.push_back(uv - hi);
                        gv.push_back(-ev);
                    } else if (reg == 3) {
                        fc_out[static_cast<Size>(nd.xc_idx)] = S(Real{0});
                        put_out(nd, 0, S(lo));
                        gv.push_back(lo - uv);
                        gv.push_back(-ev);
                    } else if (reg == 4) {
                        fc_out[static_cast<Size>(nd.xc_idx)] = S(d.p1) * err;
                        put_out(nd, 0, S(lo));
                        gv.push_back(lo - uv);
                        gv.push_back(ev);
                    } else if (reg == 5) {
                        fc_out[static_cast<Size>(nd.xc_idx)] = S(Real{0});
                        put_out(nd, 0, S(hi));
                        const Real xdot_s = xc_dot_ptr ? xc_dot_ptr[static_cast<Size>(nd.xc_idx)] : Real{0};
                        gv.push_back(d.p1 * ev - xdot_s);
                        gv.push_back(ev);
                        if (is_slide_out) (*is_slide_out)[static_cast<Size>(nd.xc_idx)] = true;
                        if (slide_targets_out) (*slide_targets_out)[static_cast<Size>(nd.xc_idx)] = S(hi) - S(d.p0) * err;
                        if (slide_errs_out) slide_errs_out->emplace_back(nd.xc_idx, d.p0, d.p1, err);
                    } else {
                        fc_out[static_cast<Size>(nd.xc_idx)] = S(Real{0});
                        put_out(nd, 0, S(lo));
                        const Real xdot_s = xc_dot_ptr ? xc_dot_ptr[static_cast<Size>(nd.xc_idx)] : Real{0};
                        gv.push_back(-(d.p1 * ev - xdot_s));
                        gv.push_back(-ev);
                        if (is_slide_out) (*is_slide_out)[static_cast<Size>(nd.xc_idx)] = true;
                        if (slide_targets_out) (*slide_targets_out)[static_cast<Size>(nd.xc_idx)] = S(lo) - S(d.p0) * err;
                        if (slide_errs_out) slide_errs_out->emplace_back(nd.xc_idx, d.p0, d.p1, err);
                    }
                }
                break;
            }
            case ContinuousBlockKind::PIDController: {
                const S sp = read_in(nd.in_maps[0]);
                const S meas = read_in(nd.in_maps[1]);
                const S err = sp - meas;
                const S xi = xc[static_cast<Size>(nd.xc_idx)];
                S d_term = S(Real{0});
                if (d.p5 != Real{0} && d.p6 > Real{0} && nd.xc2_idx >= 0) {
                    const S xd = xc[static_cast<Size>(nd.xc2_idx)];
                    const S d_dot = (err - xd) / S(d.p6);
                    fc_out[static_cast<Size>(nd.xc2_idx)] = d_dot;
                    d_term = S(d.p5) * d_dot;
                }
                const S u_unc = S(d.p0) * err + xi + d_term;
                const Real ev = val_of(err);
                const Real uv = val_of(u_unc);
                const Real lo = d.p2;
                const Real hi = d.p3;
                const bool hold_hi = std::isfinite(hi) && uv > hi && ev > Real{0};
                const bool hold_lo = std::isfinite(lo) && uv < lo && ev < Real{0};
                fc_out[static_cast<Size>(nd.xc_idx)] = (hold_hi || hold_lo) ? S(Real{0}) : S(d.p1) * err;
                put_out(nd, 0, pl_clamp(S(lo), S(hi), u_unc));
                break;
            }
            case ContinuousBlockKind::Comparator: {
                const Real u = val_of(read_in(nd.in_maps[0]));
                const int ci = nd.cmp_idx;
                const bool st = ci >= 0 ? cmp_states[static_cast<Size>(ci)] : d.b0;
                const Real half_h = Real{0.5} * d.p1;
                if (ci >= 0) {
                    // Guard > 0 while admissible; < 0 across threshold.
                    cmp_guards[static_cast<Size>(ci)] =
                        st ? (u - (d.p0 - half_h)) : ((d.p0 + half_h) - u);
                }
                put_out(nd, 0, S(st ? d.p2 : d.p3));
                break;
            }
            default:
                break;
            }
        }
        }

        u_out.resize(sink_out_slots.size());
        for (Size i = 0; i < sink_out_slots.size(); ++i) {
            const Index cs = find_cont_slot(sink_out_slots[i]);
            u_out[i] = cs >= 0 ? cont_vals_out[static_cast<Size>(cs)] : S(ext_sig[static_cast<Size>(sink_out_slots[i])]);
        }

        if (guards_out) {
            guards_out->reserve(cmps.size() + pwas.size() * 2);
            for (Real g : cmp_guards) guards_out->push_back(g);
            for (const auto& gv : pwa_guards) {
                for (Real g : gv) guards_out->push_back(g);
            }
        }
    }

    // -------------------------------------------------------------------------
    // Evaluate guards only (double precision) given x_mna and x_c
    // -------------------------------------------------------------------------
    [[nodiscard]] std::vector<Real> eval_guards(
        const Vector& x_mna,
        const Vector& xc,
        const std::vector<Real>& ext_sig,
        Real t,
        const std::vector<int>& regions,
        const std::vector<bool>& cmp_states,
        const Real* xc_dot_ptr = nullptr) const {
        std::vector<Real> yp(probes.size(), Real{0});
        for (Size i = 0; i < probes.size(); ++i) {
            const Index idx = probes[i].mna_idx;
            if (idx >= 0 && idx < x_mna.size()) yp[i] = x_mna[idx];
        }
        std::vector<Real> xc_v(static_cast<Size>(xc.size()));
        for (Index i = 0; i < xc.size(); ++i) xc_v[static_cast<Size>(i)] = xc[i];
        std::vector<Real> fc_v, u_v, cv_v, guards;
        eval<Real>(xc_v.data(), yp.data(), ext_sig, t, /*inline_pwa=*/false,
                   regions, cmp_states, fc_v, u_v, cv_v, &guards, xc_dot_ptr);
        return guards;
    }

    // -------------------------------------------------------------------------
    // Transition a single guard descriptor (comparator flip or PWA region change)
    // -------------------------------------------------------------------------
    bool apply_guard_transition(const GuardDescriptor& gd,
                                const Vector& x_mna,
                                const Vector& xc,
                                const std::vector<Real>& ext_sig,
                                Real t,
                                std::vector<int>& regions,
                                std::vector<bool>& cmp_states,
                                const Real* dyp_dt = nullptr,
                                Vector* xdot_out = nullptr) const {
        if (gd.kind == GuardDescriptor::Kind::Comparator) {
            const auto ui = static_cast<Size>(gd.owner_idx);
            cmp_states[ui] = !cmp_states[ui];
            return true;
        }
        const auto ui = static_cast<Size>(gd.owner_idx);
        const auto& pw = pwas[ui];
        const auto& nd = nodes[pw.node_pos];
        std::vector<Real> yp(probes.size(), Real{0});
        for (Size i = 0; i < probes.size(); ++i) {
            const Index idx = probes[i].mna_idx;
            if (idx >= 0 && idx < x_mna.size()) yp[i] = x_mna[idx];
        }
        const auto read_node_val = [&](const CompiledNode& target, Size port, const std::vector<Real>& cont_vals) -> Real {
            const auto& m = target.in_maps[port];
            switch (m.mode) {
            case 0: return m.const_val;
            case 1: return (m.idx >= 0 && static_cast<Size>(m.idx) < yp.size()) ? yp[static_cast<Size>(m.idx)] : Real{0};
            case 2: return ext_sig[static_cast<Size>(m.idx)];
            case 3: return cont_vals[static_cast<Size>(m.idx)];
            case 4: return t;
            default: return Real{0};
            }
        };
        std::vector<Real> xc_v(static_cast<Size>(xc.size()));
        for (Index i = 0; i < xc.size(); ++i) xc_v[static_cast<Size>(i)] = xc[i];
        std::vector<Real> fc_v, u_v, cv_v;
        eval<Real>(xc_v.data(), yp.data(), ext_sig, t, /*inline_pwa=*/false,
                   regions, cmp_states, fc_v, u_v, cv_v, nullptr);

        const int old_reg = regions[ui];
        switch (pw.kind) {
        case ContinuousBlockKind::Limiter:
        case ContinuousBlockKind::OpAmp: {
            if (old_reg == 0) {
                regions[ui] = (gd.which == 0) ? -1 : 1;
            } else {
                regions[ui] = 0;
            }
            break;
        }
        case ContinuousBlockKind::LookupTable1D: {
            if (gd.which == 0) regions[ui] = std::max(-1, old_reg - 1);
            else regions[ui] = std::min(pw.n_knots - 1, old_reg + 1);
            break;
        }
        case ContinuousBlockKind::PIController: {
            const Real sp = read_node_val(nd, 0, cv_v);
            const Real meas = read_node_val(nd, 1, cv_v);
            const Real e = sp - meas;
            const auto& d = nd.desc;
            auto compute_de_dt = [&]() -> Real {
                const Size nx = states.size();
                const Size ny = probes.size();
                const Size N = nx + ny;
                std::vector<DynAd> xc_ad(nx), yp_ad(ny);
                for (Size i = 0; i < nx; ++i) xc_ad[i] = DynAd::seed(xc_v[i], i, N);
                for (Size j = 0; j < ny; ++j) yp_ad[j] = DynAd::seed(yp[j], nx + j, N);
                std::vector<DynAd> fc_ad, u_ad, cv_ad;
                eval<DynAd>(xc_ad.data(), yp_ad.data(), ext_sig, t, /*inline_pwa=*/false,
                            regions, cmp_states, fc_ad, u_ad, cv_ad, nullptr);
                auto read_ad = [&](Size port) -> DynAd {
                    const auto& m = nd.in_maps[port];
                    switch (m.mode) {
                    case 0: return DynAd(m.const_val);
                    case 1: return yp_ad[static_cast<Size>(m.idx)];
                    case 2: return DynAd(ext_sig[static_cast<Size>(m.idx)]);
                    case 3: return cv_ad[static_cast<Size>(m.idx)];
                    case 4: return DynAd(t);
                    default: return DynAd(Real{0});
                    }
                };
                const DynAd e_ad = read_ad(0) - read_ad(1);
                Real de_dt = Real{0};
                for (Size i = 0; i < nx; ++i) {
                    const Real xdot_i = (xdot_out && static_cast<Index>(xdot_out->size()) > static_cast<Index>(i)
                                         && is_sliding_state(i, regions))
                        ? (*xdot_out)[static_cast<Index>(i)]
                        : fc_v[i];
                    de_dt += e_ad.deriv(i) * xdot_i;
                }
                if (dyp_dt) {
                    for (Size j = 0; j < ny; ++j) {
                        de_dt += e_ad.deriv(nx + j) * dyp_dt[j];
                    }
                }
                if (uses_time) {
                    std::vector<Real> fc_t, u_t, cv_t;
                    eval<Real>(xc_v.data(), yp.data(), ext_sig, t + Real{1}, /*inline_pwa=*/false,
                               regions, cmp_states, fc_t, u_t, cv_t, nullptr);
                    const Real e_t1 = read_node_val(nd, 0, cv_t) - read_node_val(nd, 1, cv_t);
                    de_dt += (e_t1 - e);
                }
                return de_dt;
            };
            if (old_reg == 0) {
                if (gd.which == 1) regions[ui] = (e >= Real{0}) ? 1 : 2;
                else regions[ui] = (e <= Real{0}) ? 3 : 4;
            } else if (old_reg == 1) {
                if (gd.which == 2) {
                    const Real de_dt = (e > Real{0} && d.p0 != Real{0}) ? compute_de_dt() : Real{0};
                    if (e > Real{0} && d.p0 != Real{0} && d.p1 * e + d.p0 * de_dt > Real{0}) {
                        regions[ui] = 5;
                        if (xdot_out && nd.xc_idx >= 0 && nd.xc_idx < xdot_out->size()) {
                            (*xdot_out)[nd.xc_idx] = -d.p0 * de_dt;
                        }
                    } else {
                        regions[ui] = 0;
                    }
                } else {
                    regions[ui] = 2;
                }
            } else if (old_reg == 2) {
                regions[ui] = (gd.which == 2) ? 0 : 1;
            } else if (old_reg == 3) {
                if (gd.which == 4) {
                    const Real de_dt = (e < Real{0} && d.p0 != Real{0}) ? compute_de_dt() : Real{0};
                    if (e < Real{0} && d.p0 != Real{0} && d.p1 * e + d.p0 * de_dt < Real{0}) {
                        regions[ui] = 6;
                        if (xdot_out && nd.xc_idx >= 0 && nd.xc_idx < xdot_out->size()) {
                            (*xdot_out)[nd.xc_idx] = -d.p0 * de_dt;
                        }
                    } else {
                        regions[ui] = 0;
                    }
                } else {
                    regions[ui] = 4;
                }
            } else if (old_reg == 4) {
                regions[ui] = (gd.which == 4) ? 0 : 3;
            } else if (old_reg == 5) {
                regions[ui] = (gd.which == 6) ? 0 : 2;
                if (regions[ui] == 0 && xdot_out && nd.xc_idx >= 0 && nd.xc_idx < xdot_out->size()) {
                    (*xdot_out)[nd.xc_idx] = d.p1 * e;
                }
            } else {
                regions[ui] = (gd.which == 8) ? 0 : 4;
                if (regions[ui] == 0 && xdot_out && nd.xc_idx >= 0 && nd.xc_idx < xdot_out->size()) {
                    (*xdot_out)[nd.xc_idx] = d.p1 * e;
                }
            }
            break;
        }
        case ContinuousBlockKind::Integrator: {
            if (old_reg == 0) regions[ui] = (gd.which == 0) ? -1 : 1;
            else regions[ui] = 0;
            break;
        }
        default:
            break;
        }
        return regions[ui] != old_reg;
    }

    // -------------------------------------------------------------------------
    // Settle discrete regions (and optionally comparators) at (x_mna, xc, t)
    // Used at t_start (consistent initial mode) and zero-time cascades.
    // -------------------------------------------------------------------------
    bool settle_modes(const Vector& x_mna,
                      const Vector& xc,
                      const std::vector<Real>& ext_sig,
                      Real t,
                      std::vector<int>& regions,
                      std::vector<bool>& cmp_states,
                      bool settle_comparators,
                      Real tol = Real{1e-12},
                      int skip_pwa_idx = -1) const {
        std::vector<Real> yp(probes.size(), Real{0});
        for (Size i = 0; i < probes.size(); ++i) {
            const Index idx = probes[i].mna_idx;
            if (idx >= 0 && idx < x_mna.size()) yp[i] = x_mna[idx];
        }
        std::vector<Real> xc_v(static_cast<Size>(xc.size()));
        for (Index i = 0; i < xc.size(); ++i) xc_v[static_cast<Size>(i)] = xc[i];

        bool any_changed = false;
        for (int iter = 0; iter < 32; ++iter) {
            bool changed = false;
            std::vector<Real> fc_v, u_v, cv_v;
            eval<Real>(xc_v.data(), yp.data(), ext_sig, t, /*inline_pwa=*/false,
                       regions, cmp_states, fc_v, u_v, cv_v, nullptr);

            auto val_port = [&](const CompiledNode& nd, Size port) -> Real {
                const auto& m = nd.in_maps[port];
                switch (m.mode) {
                case 0: return m.const_val;
                case 1: return yp[static_cast<Size>(m.idx)];
                case 2: return ext_sig[static_cast<Size>(m.idx)];
                case 3: return cv_v[static_cast<Size>(m.idx)];
                case 4: return t;
                default: return Real{0};
                }
            };

            if (settle_comparators) {
                for (Size i = 0; i < cmps.size(); ++i) {
                    const auto& c = cmps[i];
                    const auto& nd = nodes[c.node_pos];
                    const Real u = val_port(nd, 0);
                    const Real half = Real{0.5} * c.hysteresis;
                    if (!cmp_states[i] && u > c.threshold + half + tol) {
                        cmp_states[i] = true;
                        changed = true;
                    } else if (cmp_states[i] && u < c.threshold - half - tol) {
                        cmp_states[i] = false;
                        changed = true;
                    }
                }
            }
            for (Size i = 0; i < pwas.size(); ++i) {
                if (static_cast<int>(i) == skip_pwa_idx) continue;
                const auto& pw = pwas[i];
                const auto& nd = nodes[pw.node_pos];
                const auto& d = nd.desc;
                int want = regions[i];
                if (pw.kind == ContinuousBlockKind::Limiter || pw.kind == ContinuousBlockKind::OpAmp) {
                    const Real raw = (pw.kind == ContinuousBlockKind::Limiter)
                        ? val_port(nd, 0)
                        : d.p0 * (val_port(nd, 0) - val_port(nd, 1));
                    if (std::isfinite(pw.lo) && raw < pw.lo - tol) want = -1;
                    else if (std::isfinite(pw.hi) && raw > pw.hi + tol) want = 1;
                    else want = 0;
                } else if (pw.kind == ContinuousBlockKind::LookupTable1D) {
                    const Real xv = val_port(nd, 0);
                    const int n = pw.n_knots;
                    if (n >= 2) {
                        const int cur = regions[i];
                        const bool lo_ok = (cur <= -1) || (xv >= d.vec0[static_cast<Size>(cur)] - tol);
                        const bool hi_ok = (cur >= n - 1) || (xv <= d.vec0[static_cast<Size>(cur + 1)] + tol);
                        if (lo_ok && hi_ok) {
                            want = cur;
                        } else if (xv < d.vec0.front() - tol) {
                            want = -1;
                        } else if (xv >= d.vec0.back() - tol) {
                            want = n - 1;
                        } else {
                            want = n - 2;
                            for (int k = 0; k + 1 < n; ++k) {
                                if (xv < d.vec0[static_cast<Size>(k + 1)]) {
                                    want = k;
                                    break;
                                }
                            }
                        }
                    }
                } else if (pw.kind == ContinuousBlockKind::PIController) {
                    const Real sp = val_port(nd, 0);
                    const Real meas = val_port(nd, 1);
                    const Real e = sp - meas;
                    const Real xi = xc[nd.xc_idx];
                    const Real uv = d.p0 * e + xi;
                    const int cur = regions[i];
                    if (cur == 5) {
                        const Real slide_tol = Real{1e-6} * (Real{1} + std::abs(pw.hi));
                        if (std::isfinite(pw.hi) && std::abs(uv - pw.hi) <= slide_tol && e >= -tol) {
                            want = 5;
                        } else if (std::isfinite(pw.hi) && uv > pw.hi + tol) {
                            want = (e >= Real{0}) ? 1 : 2;
                        } else if (std::isfinite(pw.lo) && uv < pw.lo - tol) {
                            want = (e <= Real{0}) ? 3 : 4;
                        } else {
                            want = 0;
                        }
                    } else if (cur == 6) {
                        const Real slide_tol = Real{1e-6} * (Real{1} + std::abs(pw.lo));
                        if (std::isfinite(pw.lo) && std::abs(uv - pw.lo) <= slide_tol && e <= tol) {
                            want = 6;
                        } else if (std::isfinite(pw.hi) && uv > pw.hi + tol) {
                            want = (e >= Real{0}) ? 1 : 2;
                        } else if (std::isfinite(pw.lo) && uv < pw.lo - tol) {
                            want = (e <= Real{0}) ? 3 : 4;
                        } else {
                            want = 0;
                        }
                    } else if (cur == 1 || cur == 2) {
                        if (std::isfinite(pw.hi) && uv >= pw.hi - tol) want = (e >= Real{0}) ? 1 : 2;
                        else if (std::isfinite(pw.lo) && uv < pw.lo - tol) want = (e <= Real{0}) ? 3 : 4;
                        else want = 0;
                    } else if (cur == 3 || cur == 4) {
                        if (std::isfinite(pw.lo) && uv <= pw.lo + tol) want = (e <= Real{0}) ? 3 : 4;
                        else if (std::isfinite(pw.hi) && uv > pw.hi + tol) want = (e >= Real{0}) ? 1 : 2;
                        else want = 0;
                    } else {
                        if (std::isfinite(pw.hi) && uv > pw.hi + tol) {
                            want = (e >= Real{0}) ? 1 : 2;
                        } else if (std::isfinite(pw.lo) && uv < pw.lo - tol) {
                            want = (e <= Real{0}) ? 3 : 4;
                        } else {
                            want = 0;
                        }
                    }
                } else if (pw.kind == ContinuousBlockKind::Integrator) {
                    const Real u = val_port(nd, 0);
                    const Real xi = xc[nd.xc_idx];
                    const Real du = d.p0 * u;
                    const int cur = regions[i];
                    if (cur == 1) {
                        if (std::isfinite(pw.hi) && xi >= pw.hi - tol && du >= -tol) want = 1;
                        else if (std::isfinite(pw.lo) && xi <= pw.lo + tol && du < -tol) want = -1;
                        else want = 0;
                    } else if (cur == -1) {
                        if (std::isfinite(pw.lo) && xi <= pw.lo + tol && du <= tol) want = -1;
                        else if (std::isfinite(pw.hi) && xi >= pw.hi - tol && du > tol) want = 1;
                        else want = 0;
                    } else {
                        if (std::isfinite(pw.hi) && xi >= pw.hi - tol && du > tol) want = 1;
                        else if (std::isfinite(pw.lo) && xi <= pw.lo + tol && du < -tol) want = -1;
                        else want = 0;
                    }
                }
                if (want != regions[i]) {
                    regions[i] = want;
                    changed = true;
                }
            }
            if (!changed) break;
            any_changed = true;
        }
        return any_changed;
    }

    // -------------------------------------------------------------------------
    // Implicit MNA step solve + exact AD Schur Jacobian
    // Solves F_c(x_c, y_probe(x_mna)) = a*x_c + r - f_c(x_c, y_probe) = 0,
    // stamps f_nl[row] += gain * u_out,
    // and J_nl(row, probe_col) += gain * (dh/dy + dh/dx_c * S_c^-1 * df_c/dy).
    // -------------------------------------------------------------------------
    /// solve_and_stamp's 2-cycle (`xa`, `xb` its two iterates): each state that
    /// differs must be an inline bounded Integrator whose iterates straddle a
    /// bound; it is set to that bound. False (nothing set) otherwise.
    bool snap_to_integrator_bounds_(Vector& xa, const Vector& xb, Real a_coef) const {
        Vector out = xa;
        bool any = false;
        for (Index i = 0; i < xa.size(); ++i) {
            if (std::abs(xa[i] - xb[i]) <= Real{1e-13} * (Real{1} + std::abs(xa[i]))) continue;
            const CompiledNode* n = nullptr;
            for (const auto& nd : nodes) {
                if (nd.xc_idx == i && (nd.desc.kind == ContinuousBlockKind::Integrator
                                       || nd.desc.kind == ContinuousBlockKind::PIController))
                    n = &nd;
            }
            if (n == nullptr) return false;
            const Real a = std::min(xa[i], xb[i]), b = std::max(xa[i], xb[i]);
            // Integrator: the state at its bound. PI: u = Kp*err + x_i at its bound;
            // the cycle's two roots differ by Ki*err/a_coef (integrating vs held),
            // which gives err, so the held state is bound -/+ Kp*a_coef*(b - a)/Ki.
            Real lo = n->desc.p1, hi = n->desc.p2;
            if (n->desc.kind == ContinuousBlockKind::PIController) {
                const Real kp = n->desc.p0, ki = n->desc.p1;
                if (!(ki > Real{0}) || !std::isfinite(a_coef)) return false;
                const Real kpe = kp * a_coef * (b - a) / ki;   // Kp*|err|
                lo = n->desc.p2 + kpe;
                hi = n->desc.p3 - kpe;
            }
            if (std::isfinite(hi) && a <= hi && hi <= b) out[i] = hi;
            else if (std::isfinite(lo) && a <= lo && lo <= b) out[i] = lo;
            else return false;
            any = true;
        }
        if (any) xa = out;
        return any;
    }

    void solve_and_stamp(const Vector& x_mna,
                         const device::StepCtx& ctx,
                         const Vector& xc_n,
                         const Vector& xdot_c_n,
                         const Vector& xc_gamma,
                         const std::vector<Real>& ext_sig,
                         bool inline_pwa,
                         const std::vector<int>& regions,
                         const std::vector<bool>& cmp_states,
                         Vector& xc_out,
                         std::vector<Real>& cont_vals_out,
                         sparse::Matrix* J_nl,
                         Vector* f_nl) const {
        const Size nx = states.size();
        const Size ny = probes.size();
        const Size nu = sink_out_slots.size();
        const Size N = nx + ny;
        if (continuous_solve_fail_h_above > Real{0} && ctx.formula == device::Formula::Bdf2Stage2
            && J_nl == nullptr && ctx.h > continuous_solve_fail_h_above
            && ctx.t <= continuous_solve_fail_t_until) [[unlikely]] {
            throw ContinuousSolveError("continuous control subgraph: the Newton solve of its states "
                                       "did not converge at t = " + std::to_string(ctx.t) +
                                       " (test fault injection)");
        }

        std::vector<DynAd> yp_ad(ny);
        for (Size j = 0; j < ny; ++j) {
            const Index idx = probes[j].mna_idx;
            const Real v = (idx >= 0 && idx < x_mna.size()) ? x_mna[idx] : Real{0};
            yp_ad[j] = DynAd::seed(v, nx + j, N);
        }

        if (xc_out.size() != static_cast<Index>(nx)) {
            xc_out = xc_n;
        }

        std::vector<DynAd> fc_ad, u_ad, cv_ad;
        DenseMatrix du_dy = DenseMatrix::Zero(static_cast<Index>(nu), static_cast<Index>(ny));

        if (nx == 0 || ctx.formula == device::Formula::Dc) {
            if (ctx.formula == device::Formula::Dc && xc_n.size() == static_cast<Index>(nx)) {
                xc_out = xc_n;
            }
            std::vector<DynAd> xc_ad(nx);
            for (Size i = 0; i < nx; ++i) {
                xc_ad[i] = DynAd::seed(xc_out[static_cast<Index>(i)], i, N);
            }
            eval<DynAd>(xc_ad.data(), yp_ad.data(), ext_sig, ctx.t, inline_pwa,
                        regions, cmp_states, fc_ad, u_ad, cv_ad, nullptr);
            for (Size r = 0; r < nu; ++r) {
                for (Size j = 0; j < ny; ++j) {
                    du_dy(static_cast<Index>(r), static_cast<Index>(j)) = u_ad[r].deriv(nx + j);
                }
            }
        } else {
            const Real a = device::formula_a(ctx);
            Vector r_vec(static_cast<Index>(nx));
            for (Size i = 0; i < nx; ++i) {
                const Index ii = static_cast<Index>(i);
                r_vec[ii] = device::history_term(
                    ctx,
                    ii < xc_n.size() ? xc_n[ii] : Real{0},
                    ii < xdot_c_n.size() ? xdot_c_n[ii] : Real{0},
                    ii < xc_gamma.size() ? xc_gamma[ii] : Real{0});
            }

            std::vector<DynAd> xc_ad(nx);
            DenseMatrix Sc(static_cast<Index>(nx), static_cast<Index>(nx));
            DenseMatrix df_dy(static_cast<Index>(nx), static_cast<Index>(ny));
            DenseMatrix dh_dx(static_cast<Index>(nu), static_cast<Index>(nx));
            DenseMatrix dh_dy(static_cast<Index>(nu), static_cast<Index>(ny));
            Vector Fc(static_cast<Index>(nx));
            Eigen::PartialPivLU<DenseMatrix> lu;
            std::vector<bool> is_slide;
            std::vector<DynAd> slide_targets;

            // An x_c left unconverged would be stamped silently, with u and its
            // Jacobian from the iterate before the last dx: a failed solve instead.
            constexpr int kMaxIt = 16;
            bool converged = false;
            Real last_res = Real{0};
            Vector x_back1 = xc_out, x_back2 = xc_out;   // the last two iterates
            for (int it = 0; it < kMaxIt; ++it) {
                for (Size i = 0; i < nx; ++i) {
                    xc_ad[i] = DynAd::seed(xc_out[static_cast<Index>(i)], i, N);
                }
                eval<DynAd>(xc_ad.data(), yp_ad.data(), ext_sig, ctx.t, inline_pwa,
                            regions, cmp_states, fc_ad, u_ad, cv_ad, nullptr, nullptr,
                            &is_slide, &slide_targets);

                Real max_res = Real{0};
                Real scale_x = Real{1};
                for (Size i = 0; i < nx; ++i) {
                    const Index ii = static_cast<Index>(i);
                    if (is_slide[i]) {
                        Fc[ii] = xc_out[ii] - slide_targets[i].value();
                        max_res = std::max(max_res, std::abs(Fc[ii]));
                        scale_x = std::max(scale_x, Real{1} + std::abs(xc_out[ii]));
                        for (Size c = 0; c < nx; ++c) {
                            Sc(ii, static_cast<Index>(c)) =
                                (i == c ? Real{1} : Real{0}) - slide_targets[i].deriv(c);
                        }
                    } else {
                        Fc[ii] = a * xc_out[ii] + r_vec[ii] - fc_ad[i].value();
                        max_res = std::max(max_res, std::abs(Fc[ii]));
                        scale_x = std::max(scale_x, a * std::abs(xc_out[ii]));
                        for (Size c = 0; c < nx; ++c) {
                            Sc(ii, static_cast<Index>(c)) =
                                (i == c ? a : Real{0}) - fc_ad[i].deriv(c);
                        }
                    }
                }
                lu.compute(Sc);
                last_res = max_res / scale_x;
                if (max_res <= Real{1e-13} * scale_x) {
                    converged = true;
                    break;
                }
                const Vector dx = lu.solve(-Fc);
                xc_out += dx;
                const bool small = dx.cwiseAbs().maxCoeff()
                    <= Real{1e-13} * (Real{1} + xc_out.cwiseAbs().maxCoeff());
                // A bounded integrator whose bound is crossed in the second half of
                // the step has no root: Newton alternates between the iterate past
                // the bound (integrating) and the one short of it (held). Its
                // solution is its closed form, the state AT the bound; any other
                // 2-cycle fails the solve.
                bool at_bound = false;
                if (!small && it >= 2 && (xc_out - x_back2).cwiseAbs().maxCoeff()
                        <= Real{1e-13} * (Real{1} + xc_out.cwiseAbs().maxCoeff())) {
                    at_bound = snap_to_integrator_bounds_(xc_out, x_back1, a);
                    if (!at_bound) break;
                }
                x_back2 = x_back1;
                x_back1 = xc_out;
                if (small || at_bound) {
                    // Refresh one final AD pass at exact converged x_c
                    for (Size i = 0; i < nx; ++i) {
                        xc_ad[i] = DynAd::seed(xc_out[static_cast<Index>(i)], i, N);
                    }
                    eval<DynAd>(xc_ad.data(), yp_ad.data(), ext_sig, ctx.t, inline_pwa,
                                regions, cmp_states, fc_ad, u_ad, cv_ad, nullptr, nullptr,
                                &is_slide, &slide_targets);
                    for (Size i = 0; i < nx; ++i) {
                        const Index ii = static_cast<Index>(i);
                        for (Size c = 0; c < nx; ++c) {
                            if (is_slide[i]) {
                                Sc(ii, static_cast<Index>(c)) =
                                    (i == c ? Real{1} : Real{0}) - slide_targets[i].deriv(c);
                            } else {
                                Sc(ii, static_cast<Index>(c)) =
                                    (i == c ? a : Real{0}) - fc_ad[i].deriv(c);
                            }
                        }
                    }
                    lu.compute(Sc);
                    converged = true;
                    break;
                }
            }
            if (!converged) {
                std::ostringstream os;
                os << "continuous control subgraph: the Newton solve of its states did "
                      "not converge in " << kMaxIt << " iterations at t = " << ctx.t
                   << " (scaled residual " << last_res << ")";
                throw ContinuousSolveError(os.str());
            }

            // Exact Implicit Function Theorem sensitivity:
            // du/dy = dh/dy + (dh/dx_c) * S_c^-1 * (df_c/dy)
            for (Size i = 0; i < nx; ++i) {
                for (Size j = 0; j < ny; ++j) {
                    df_dy(static_cast<Index>(i), static_cast<Index>(j)) = is_slide[i]
                        ? slide_targets[i].deriv(nx + j)
                        : fc_ad[i].deriv(nx + j);
                }
            }
            for (Size r = 0; r < nu; ++r) {
                for (Size i = 0; i < nx; ++i) {
                    dh_dx(static_cast<Index>(r), static_cast<Index>(i)) = u_ad[r].deriv(i);
                }
                for (Size j = 0; j < ny; ++j) {
                    dh_dy(static_cast<Index>(r), static_cast<Index>(j)) = u_ad[r].deriv(nx + j);
                }
            }
            if (nu > 0 && ny > 0) {
                const DenseMatrix dxc_dy = lu.solve(df_dy);
                du_dy.noalias() = dh_dy + dh_dx * dxc_dy;
            }
        }

        cont_vals_out.resize(cv_ad.size());
        for (Size i = 0; i < cv_ad.size(); ++i) cont_vals_out[i] = cv_ad[i].value();

        if (f_nl) {
            for (const auto& s : sinks) {
                if (s.mna_row >= 0 && s.mna_row < f_nl->size() && s.out_idx >= 0) {
                    (*f_nl)[s.mna_row] += s.gain * u_ad[static_cast<Size>(s.out_idx)].value();
                }
            }
        }
        if (J_nl) {
            for (const auto& s : sinks) {
                if (s.mna_row < 0 || s.mna_row >= J_nl->rows() || s.out_idx < 0) continue;
                for (Size j = 0; j < ny; ++j) {
                    const Index col = probes[j].mna_idx;
                    if (col < 0 || col >= J_nl->cols()) continue;
                    const Real entry = s.gain * du_dy(s.out_idx, static_cast<Index>(j));
                    if (entry != Real{0}) {
                        J_nl->coeffRef(s.mna_row, col) += entry;
                    }
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // Exact piecewise-affine matrices for dsed augmentation:
    //   dx_c/dt = A_c x_c + B_cy y_probe + b_c
    //   u_out   = C_hc x_c + D_hy y_probe + d_h
    // -------------------------------------------------------------------------
    struct AffineMatrices {
        struct SlideRow {
            Index xc_idx = -1;
            Real kp = Real{0};
            Real ki = Real{0};
            std::vector<Real> de_dxc;
            std::vector<Real> de_dyp;
            Real de_dt = Real{0};
        };
        DenseMatrix A_c;
        DenseMatrix B_cy;
        Vector b_c;
        DenseMatrix C_hc;
        DenseMatrix D_hy;
        Vector d_h;
        // Optional time slope (if uses_time):
        Vector b_ct;
        Vector d_ht;
        std::vector<SlideRow> slide_rows;
    };

    [[nodiscard]] AffineMatrices extract_affine(
        const std::vector<Real>& ext_sig,
        Real t,
        const std::vector<int>& regions,
        const std::vector<bool>& cmp_states) const {
        if (!all_pwa) {
            throw UnsupportedError(
                "dsed", "continuous_block", first_non_pwa_block, first_non_pwa_kind,
                "dsed: continuous block '" + first_non_pwa_block + "' ("
                + first_non_pwa_kind + ") is nonlinear (not piecewise-affine). "
                "Use engine='trbdf2' or 'pwl'.");
        }
        const Size nx = states.size();
        const Size ny = probes.size();
        const Size nu = sink_out_slots.size();
        const Size N = nx + ny;

        std::vector<DynAd> xc_ad(nx);
        std::vector<DynAd> yp_ad(ny);
        for (Size i = 0; i < nx; ++i) xc_ad[i] = DynAd::seed(Real{0}, i, N);
        for (Size j = 0; j < ny; ++j) yp_ad[j] = DynAd::seed(Real{0}, nx + j, N);

        std::vector<DynAd> fc_ad, u_ad, cv_ad;
        std::vector<std::tuple<Index, Real, Real, DynAd>> slide_errs0;
        eval<DynAd>(xc_ad.data(), yp_ad.data(), ext_sig, t, /*inline_pwa=*/false,
                    regions, cmp_states, fc_ad, u_ad, cv_ad, nullptr, nullptr,
                    nullptr, nullptr, &slide_errs0);

        AffineMatrices m;
        m.A_c = DenseMatrix::Zero(static_cast<Index>(nx), static_cast<Index>(nx));
        m.B_cy = DenseMatrix::Zero(static_cast<Index>(nx), static_cast<Index>(ny));
        m.b_c = Vector::Zero(static_cast<Index>(nx));
        m.C_hc = DenseMatrix::Zero(static_cast<Index>(nu), static_cast<Index>(nx));
        m.D_hy = DenseMatrix::Zero(static_cast<Index>(nu), static_cast<Index>(ny));
        m.d_h = Vector::Zero(static_cast<Index>(nu));
        m.b_ct = Vector::Zero(static_cast<Index>(nx));
        m.d_ht = Vector::Zero(static_cast<Index>(nu));

        for (Size i = 0; i < nx; ++i) {
            const Index ii = static_cast<Index>(i);
            m.b_c[ii] = fc_ad[i].value();
            for (Size c = 0; c < nx; ++c) m.A_c(ii, static_cast<Index>(c)) = fc_ad[i].deriv(c);
            for (Size j = 0; j < ny; ++j) m.B_cy(ii, static_cast<Index>(j)) = fc_ad[i].deriv(nx + j);
        }
        for (Size r = 0; r < nu; ++r) {
            const Index rr = static_cast<Index>(r);
            m.d_h[rr] = u_ad[r].value();
            for (Size c = 0; c < nx; ++c) m.C_hc(rr, static_cast<Index>(c)) = u_ad[r].deriv(c);
            for (Size j = 0; j < ny; ++j) m.D_hy(rr, static_cast<Index>(j)) = u_ad[r].deriv(nx + j);
        }

        m.slide_rows.reserve(slide_errs0.size());
        for (const auto& tup : slide_errs0) {
            AffineMatrices::SlideRow sr;
            sr.xc_idx = std::get<0>(tup);
            sr.kp = std::get<1>(tup);
            sr.ki = std::get<2>(tup);
            const DynAd& e_ad = std::get<3>(tup);
            sr.de_dxc.resize(nx);
            sr.de_dyp.resize(ny);
            for (Size c = 0; c < nx; ++c) sr.de_dxc[c] = e_ad.deriv(c);
            for (Size j = 0; j < ny; ++j) sr.de_dyp[j] = e_ad.deriv(nx + j);
            m.slide_rows.push_back(std::move(sr));
        }

        if (uses_time) {
            std::vector<DynAd> fc_t, u_t, cv_t;
            std::vector<std::tuple<Index, Real, Real, DynAd>> slide_errs1;
            eval<DynAd>(xc_ad.data(), yp_ad.data(), ext_sig, t + Real{1}, /*inline_pwa=*/false,
                        regions, cmp_states, fc_t, u_t, cv_t, nullptr, nullptr,
                        nullptr, nullptr, &slide_errs1);
            for (Size i = 0; i < nx; ++i) m.b_ct[static_cast<Index>(i)] = fc_t[i].value() - m.b_c[static_cast<Index>(i)];
            for (Size r = 0; r < nu; ++r) m.d_ht[static_cast<Index>(r)] = u_t[r].value() - m.d_h[static_cast<Index>(r)];
            for (Size k = 0; k < m.slide_rows.size() && k < slide_errs1.size(); ++k) {
                m.slide_rows[k].de_dt = std::get<3>(slide_errs1[k]).value() - std::get<3>(slide_errs0[k]).value();
            }
            // Shift constants back to t = 0 baseline: f(t) = b_c(0) + b_ct * t
            m.b_c -= m.b_ct * t;
            m.d_h -= m.d_ht * t;
        }
        return m;
    }
};

// =============================================================================
// Runtime state & solver integration wrapper for a compiled ContinuousSubgraph
// (participates in StatefulHistories / trbdf2 / pwl / dsed / SolverSnapshot)
// =============================================================================

struct ContinuousRuntimeState {
    const ContinuousSubgraph* sg = nullptr;
    Vector xc_n;        // committed x_c at t_n
    Vector xdot_n;      // committed f_c(x_{c,n}, y_n)
    Vector xc_gamma;    // stage-1 capture at t + gamma*h
    Vector xc_work;     // scratch for Newton / stages
    Vector stage_psi;   // ESDIRK4(3) stage base psi
    Vector stage_q0;    // ESDIRK4(3) step-start q0
    Vector stage_d1;    // TR-BDF2 / ESDIRK scratch
    std::vector<int> regions;
    std::vector<bool> cmp_states;
    std::vector<Real> cont_vals;   // latest continuous slot values

    struct Rollback {
        Vector xc_n, xdot_n, xc_gamma, xc_work;
        std::vector<int> regions;
        std::vector<bool> cmp_states;
        std::vector<Real> cont_vals;
    };

    void init(const ContinuousSubgraph* model) {
        sg = model;
        if (!sg || !sg->active) {
            xc_n.resize(0);
            xdot_n.resize(0);
            xc_gamma.resize(0);
            xc_work.resize(0);
            stage_psi.resize(0);
            stage_q0.resize(0);
            regions.clear();
            cmp_states.clear();
            cont_vals.clear();
            return;
        }
        const Index nx = static_cast<Index>(sg->states.size());
        xc_n.resize(nx);
        for (Index i = 0; i < nx; ++i) {
            xc_n[i] = sg->states[static_cast<Size>(i)].x0;
        }
        xdot_n = Vector::Zero(nx);
        xc_gamma = xc_n;
        xc_work = xc_n;
        stage_psi = xc_n;
        stage_q0 = xc_n;
        sg->default_mode(regions, cmp_states);
        cont_vals.assign(sg->cont_slot_ids.size(), Real{0});
    }

    [[nodiscard]] bool any() const noexcept {
        return sg != nullptr && sg->active;
    }

    [[nodiscard]] Size mode_signature() const noexcept {
        Size h = 14695981039346656037ULL;
        for (int r : regions) {
            h ^= static_cast<Size>(r + 17);
            h *= 1099511628211ULL;
        }
        for (bool b : cmp_states) {
            h ^= static_cast<Size>(b ? 1 : 0);
            h *= 1099511628211ULL;
        }
        return h;
    }

    [[nodiscard]] Rollback snapshot() const {
        return {xc_n, xdot_n, xc_gamma, xc_work, regions, cmp_states, cont_vals};
    }
    void restore(const Rollback& rb) {
        xc_n = rb.xc_n;
        xdot_n = rb.xdot_n;
        xc_gamma = rb.xc_gamma;
        xc_work = rb.xc_work;
        regions = rb.regions;
        cmp_states = rb.cmp_states;
        cont_vals = rb.cont_vals;
    }

    void refresh_derivatives(const Vector& x_mna,
                             const std::vector<Real>& ext_sig,
                             Real t,
                             bool inline_pwa) {
        if (!any()) return;
        const Size nx = sg->states.size();
        const Size ny = sg->probes.size();
        std::vector<Real> yp(ny, Real{0});
        for (Size j = 0; j < ny; ++j) {
            const Index idx = sg->probes[j].mna_idx;
            if (idx >= 0 && idx < x_mna.size()) yp[j] = x_mna[idx];
        }
        std::vector<Real> xc_v(nx);
        for (Size i = 0; i < nx; ++i) xc_v[i] = xc_n[static_cast<Index>(i)];
        std::vector<Real> fc_v, u_v;
        sg->eval<Real>(xc_v.data(), yp.data(), ext_sig, t, inline_pwa,
                       regions, cmp_states, fc_v, u_v, cont_vals, nullptr);
        for (Size i = 0; i < nx; ++i) {
            if (!sg->is_sliding_state(i, regions)) {
                xdot_n[static_cast<Index>(i)] = fc_v[i];
            }
        }
    }

    void commit(const Vector& x_mna,
                Real h,
                device::Formula formula,
                Real t,
                const std::vector<Real>& ext_sig,
                bool inline_pwa,
                const Vector* stage_base_ptr = nullptr) {
        if (!any()) return;
        const device::StepCtx ctx{t, formula, h};
        const Vector& base = (formula == device::Formula::BackwardEuler && stage_base_ptr)
            ? *stage_base_ptr : xc_n;
        Vector dummy_x = base;
        sg->solve_and_stamp(x_mna, ctx, base, xdot_n, xc_gamma, ext_sig,
                            inline_pwa, regions, cmp_states, dummy_x,
                            cont_vals, nullptr, nullptr);
        const Real a = device::formula_a(ctx);
        const Index nx = static_cast<Index>(sg->states.size());
        Vector slide_rate = xdot_n;
        for (Index i = 0; i < nx; ++i) {
            if (sg->is_sliding_state(static_cast<Size>(i), regions)) {
                const Real qn = i < base.size() ? base[i] : Real{0};
                const Real qdn = i < xdot_n.size() ? xdot_n[i] : Real{0};
                const Real qg = i < xc_gamma.size() ? xc_gamma[i] : Real{0};
                slide_rate[i] = device::formula_rate(ctx, a, dummy_x[i], qn, qdn, qg);
            }
        }
        xc_n = dummy_x;
        xc_work = xc_n;
        refresh_derivatives(x_mna, ext_sig, t, inline_pwa);
        for (Index i = 0; i < nx; ++i) {
            if (sg->is_sliding_state(static_cast<Size>(i), regions)) {
                xdot_n[i] = slide_rate[i];
            }
        }
    }

    void capture_gamma(const Vector& x_g_mna,
                       Real hg,
                       Real t_g,
                       const std::vector<Real>& ext_sig,
                       bool inline_pwa) {
        if (!any()) return;
        const device::StepCtx ctx{t_g, device::Formula::Trapezoidal, hg};
        Vector xg_c = xc_n;
        sg->solve_and_stamp(x_g_mna, ctx, xc_n, xdot_n, xc_gamma, ext_sig,
                            inline_pwa, regions, cmp_states, xg_c,
                            cont_vals, nullptr, nullptr);
        xc_gamma = xg_c;
        xc_work = xg_c;
    }

    void serialize(std::vector<Real>& out) const {
        if (!any()) return;
        out.clear();
        for (Index i = 0; i < xc_n.size(); ++i) out.push_back(xc_n[i]);
        for (Index i = 0; i < xdot_n.size(); ++i) out.push_back(xdot_n[i]);
        for (Index i = 0; i < xc_gamma.size(); ++i) out.push_back(xc_gamma[i]);
        for (int r : regions) out.push_back(static_cast<Real>(r));
        for (bool b : cmp_states) out.push_back(b ? Real{1} : Real{0});
        for (Real c : cont_vals) out.push_back(c);
    }

    [[nodiscard]] Size flat_size() const noexcept {
        if (!any()) return 0;
        return static_cast<Size>(xc_n.size() * 3) + regions.size()
            + cmp_states.size() + sg->cont_slot_ids.size();
    }

    void deserialize(const std::vector<Real>& flat) {
        if (!any()) return;
        if (flat.size() != flat_size()) {
            throw std::invalid_argument(
                "ContinuousControl: snapshot state size mismatch (expected "
                + std::to_string(flat_size()) + ", got " + std::to_string(flat.size()) + ")");
        }
        Size p = 0;
        const Index nx = static_cast<Index>(sg->states.size());
        for (Index i = 0; i < nx; ++i) xc_n[i] = flat[p++];
        for (Index i = 0; i < nx; ++i) xdot_n[i] = flat[p++];
        for (Index i = 0; i < nx; ++i) xc_gamma[i] = flat[p++];
        xc_work = xc_n;
        for (Size i = 0; i < regions.size(); ++i) regions[i] = static_cast<int>(std::llround(flat[p++]));
        for (Size i = 0; i < cmp_states.size(); ++i) cmp_states[i] = flat[p++] > Real{0.5};
        cont_vals.resize(sg->cont_slot_ids.size());
        for (Size i = 0; i < cont_vals.size(); ++i) cont_vals[i] = flat[p++];
    }
};

}  // namespace pulsim::blockchain
