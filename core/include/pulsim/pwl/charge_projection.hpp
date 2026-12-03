#pragma once

// =============================================================================
// Pulsim — the charge a start's sources push through its capacitors
// =============================================================================
//
// Shared by the stored start row of the fixed / variable-step engines
// (pwl/consistent_row.hpp) and `CircuitBuilder::initial_state()`.

#include "pulsim/models/pulse_voltage_source.hpp"
#include "pulsim/models/pwm_voltage_source.hpp"
#include "pulsim/models/sine_voltage_source.hpp"
#include "pulsim/numeric/dense.hpp"
#include "pulsim/numeric/types.hpp"
#include "pulsim/pwl/device_pool.hpp"
#include "pulsim/topology/graph.hpp"

#include <algorithm>
#include <optional>
#include <vector>

namespace pulsim::pwl {

/// The node voltages of a start once every independent voltage source holds
/// at `t`: from `xn`, the least C-weighted change Σ C_k·(v_k − target_k)² of
/// the capacitors' voltages (`caps`, `target` one per entry) under the
/// sources — the charge a source's jump pushes through the capacitors
/// (resistors, switches, diodes and inductors carry none in zero time), as
/// the exact engine projects a start and as the fixed / variable-step
/// engines' first step shares it. Nodes no capacitor or source reaches keep
/// `xn`. `dc_only`: the DC sources only (a waveform's value is the run's).
/// nullopt: a branch that could carry that charge otherwise (a controlled
/// voltage source, a current-controlled current source, a transformer, a
/// branch-form switch, a nonlinear or stateful device), the sources
/// contradict each other, or too large.
[[nodiscard]] inline std::optional<Vector> charge_projected_nodes(
        const topology::Graph& graph, const DevicePool& pool,
        const std::vector<Index>& caps, const Vector& target,
        const Vector& xn, Real t, bool dc_only) {
    constexpr Index kMaxUnknowns = 512;   // shortcut: dense, as consistent_start_row
    using SK = DevicePool::StoredKind;
    const Index nn = graph.num_nodes();
    if (pool.num_branch_switches() > 0 || xn.size() < nn) return std::nullopt;
    struct Src { Index from, to; Real V; };
    std::vector<Src> srcs;
    for (Index b = 0; b < graph.num_branches(); ++b) {
        if (graph.branch(b).kind == topology::BranchKind::Nonlinear) return std::nullopt;
        if (!pool.is_registered(b)) continue;
        const auto& br = graph.branch(b);
        Real V = Real{0};
        switch (pool.kind_of(b)) {
        case SK::VoltageSource: V = pool.voltage_source_params(b).V; break;
        case SK::PWMVoltageSource:
            if (dc_only) continue;
            V = models::PWMVoltageSource::value_at(pool.pwm_voltage_source_params(b), t);
            break;
        case SK::SineVoltageSource:
            if (dc_only) continue;
            V = models::SineVoltageSource::value_at(pool.sine_voltage_source_params(b), t);
            break;
        case SK::PulseVoltageSource:
            if (dc_only) continue;
            V = models::PulseVoltageSource::value_at(pool.pulse_voltage_source_params(b), t);
            break;
        case SK::Resistor: case SK::Switch: case SK::Capacitor: case SK::Inductor:
        case SK::Diode: case SK::CurrentSource: case SK::VCCS:
        case SK::SineCurrentSource: case SK::PulseCurrentSource: case SK::PwlCurrentSource:
            continue;
        default:
            return std::nullopt;
        }
        srcs.push_back({br.from, br.to, V});
    }
    const Index ns = static_cast<Index>(srcs.size());
    const Index N = nn + ns;
    if (N > kMaxUnknowns || N == 0) return std::nullopt;
    Real cmax = Real{0};
    for (const Index b : caps) cmax = std::max(cmax, pool.capacitor_params(b).C);
    if (!(cmax > Real{0})) return std::nullopt;
    // KKT of the change d: (Aᵀ·C·A)·d + Sᵀ·q = Aᵀ·C·(target − A·xn), S·d = V − S·xn
    // (C scaled by 1/cmax; the min-norm d leaves untouched nodes where they are)
    auto at = [&](Index nd) { return nd >= 0 ? xn[nd] : Real{0}; };
    DenseMatrix K = DenseMatrix::Zero(N, N);
    Vector r = Vector::Zero(N);
    for (Size k = 0; k < caps.size(); ++k) {
        const auto& br = graph.branch(caps[k]);
        const Real g = pool.capacitor_params(caps[k]).C / cmax;
        const Real e = g * (target[static_cast<Index>(k)] - (at(br.from) - at(br.to)));
        const Index a = br.from, c = br.to;
        if (a >= 0) { K(a, a) += g; r[a] += e; }
        if (c >= 0) { K(c, c) += g; r[c] -= e; }
        if (a >= 0 && c >= 0) { K(a, c) -= g; K(c, a) -= g; }
    }
    for (Index s = 0; s < ns; ++s) {
        const auto& sr = srcs[static_cast<Size>(s)];
        const Index row = nn + s;
        if (sr.from >= 0) { K(row, sr.from) = Real{1}; K(sr.from, row) += Real{1}; }
        if (sr.to >= 0) { K(row, sr.to) = Real{-1}; K(sr.to, row) -= Real{1}; }
        r[row] = sr.V - (at(sr.from) - at(sr.to));
    }
    if (!K.allFinite() || !r.allFinite()) return std::nullopt;
    const Vector d = K.completeOrthogonalDecomposition().solve(r);
    const Real scale = std::max({r.lpNorm<Eigen::Infinity>(), xn.head(nn).lpNorm<Eigen::Infinity>(),
                                 Real{1}});
    if (!d.allFinite() || (K * d - r).lpNorm<Eigen::Infinity>() > Real{1e-9} * scale) {
        return std::nullopt;   // the sources contradict each other
    }
    Vector y = xn;
    y.head(nn) += d.head(nn);
    return y;
}

}  // namespace pulsim::pwl
