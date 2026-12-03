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
#include "pulsim/pwl/dc_assemble.hpp"
#include "pulsim/pwl/device_pool.hpp"
#include "pulsim/topology/switch_state.hpp"
#include "pulsim/topology/graph.hpp"

#include <algorithm>
#include <exception>
#include <optional>
#include <vector>

namespace pulsim::pwl {

/// The node voltages of a start once every voltage-type element holds at
/// `t`: from `xn` (a full state vector), the least C-weighted change
/// Σ C_k·(v_k − target_k)² of the capacitors' voltages (`caps`, `target`
/// one per entry) under the circuit's constraints — the charge a source's
/// jump pushes through the capacitors, as the exact engine projects a start
/// and as the fixed / variable-step engines' first step shares it.
///
/// The constraints are the DC system's (`dc_assemble` under `mask`) with
/// every branch that carries no charge in zero time taken out: resistors,
/// conductance-form switches and diodes, VCCS, current sources and the
/// resistive / inductive Newton laws (diodes, level-1 MOSFET / IGBT) are
/// open; an inductor's (a saturable one's) current does not jump. What
/// stays carries charge: independent voltage sources, a VCVS, a CCVS, an
/// ideal transformer (its i_p = −n·i_s), a CCCS driven by one of them, an
/// ideal ON branch-form switch (one with a series R_on, or OFF, is open) as
/// long as no charge passes through it: a charge through it is the first
/// step's recorded re-initialisation, and the share is refused.
/// `mask` nullptr (the builder, before any gate is known): a branch-form
/// switch is open and, like a nonlinear capacitance, must see its voltage
/// unchanged by the result, which is then the projection with it in the
/// circuit too (it takes no charge); otherwise nullopt. Nodes no capacitor
/// or voltage-type element reaches keep `xn`. `dc_only`: the DC sources
/// only (a waveform source is open: its value is the run's). nullopt: a
/// device this does not model (a machine, a line, a gyrator, an external
/// law, a flux node), the constraints contradict each other, or too large.
[[nodiscard]] inline std::optional<Vector> charge_projected_nodes(
        const topology::Graph& graph, const DevicePool& pool,
        const std::vector<Index>& caps, const Vector& target,
        const Vector& xn, Real t, bool dc_only,
        const topology::SwitchStateMask* mask = nullptr) {
    constexpr Index kMaxUnknowns = 512;   // shortcut: dense, as consistent_start_row
    using SK = DevicePool::StoredKind;
    const Index nn = graph.num_nodes();
    const Index n = static_cast<Index>(pool.state_size(graph));
    if (xn.size() != n || n == 0 || n > kMaxUnknowns || !pool.flux_nodes().empty()) {
        return std::nullopt;
    }
    Real cmax = Real{0};
    for (const Index b : caps) cmax = std::max(cmax, pool.capacitor_params(b).C);
    if (!(cmax > Real{0})) return std::nullopt;
    const topology::SwitchStateMask off(static_cast<Size>(graph.num_switches()));
    sparse::Matrix Js;
    Vector b0;
    try {
        dc_assemble(graph, pool, mask != nullptr ? *mask : off, Js, b0, t);
    } catch (const std::exception&) {
        return std::nullopt;
    }
    if (Js.rows() != n) return std::nullopt;
    DenseMatrix K(Js);
    Vector r = -(K * xn + b0);
    K.topLeftCorner(nn, nn).setZero();   // the node block: conductances, no charge
    r.head(nn).setZero();
    const auto open = [&](Index row) {   // a branch unknown that carries no charge
        K.row(row).setZero();
        K(row, row) = Real{1};
        r[row] = Real{0};
    };
    // the branches whose voltage the result must leave as it is (see above)
    Eigen::Matrix<Index, Eigen::Dynamic, 2> held(graph.num_branches(), 2);
    Index n_held = 0;
    // ideal ON branch-form elements: the charge must not pass through them (below)
    Eigen::Matrix<Index, Eigen::Dynamic, 1> ideal_on(graph.num_branches());
    Index n_ideal = 0;
    Size sw = 0;
    for (Index b = 0; b < graph.num_branches(); ++b) {
        const auto& br = graph.branch(b);
        const bool is_sw = br.kind == topology::BranchKind::Switch;
        const bool on = is_sw && mask != nullptr && mask->get(sw);
        if (is_sw) ++sw;
        if (!pool.is_registered(b)) continue;
        if (pool.is_inductor(b)) {
            open(pool.branch_var_id_for_inductor(b, graph));
            continue;
        }
        switch (pool.kind_of(b)) {
        case SK::PWMVoltageSource: case SK::SineVoltageSource: case SK::PulseVoltageSource:
            if (dc_only) open(pool.branch_var_id_for_source(b, graph));
            break;
        case SK::Switch: case SK::Diode:
            if (pool.is_branch_form(b)) {
                if (!on || pool.branch_R_on(b) != Real{0}) open(pool.branch_var_id_for_switch(b, graph));
                else ideal_on[n_ideal++] = pool.branch_var_id_for_switch(b, graph);
                if (mask == nullptr) held.row(n_held++) << br.from, br.to;
            }
            break;
        case SK::NonlinearCapacitor: case SK::LauritzenDiode:
            held.row(n_held++) << br.from, br.to;
            break;
        case SK::Gyrator: case SK::PmsmMna: case SK::InductionMachineMna:
        case SK::ExternalDevice: case SK::ExcessLoss: case SK::TransmissionLine:
            return std::nullopt;
        default:
            break;
        }
    }
    auto at = [&](Index nd) { return nd >= 0 ? xn[nd] : Real{0}; };
    for (Size k = 0; k < caps.size(); ++k) {
        const auto& br = graph.branch(caps[k]);
        const Real g = pool.capacitor_params(caps[k]).C / cmax;
        const Real e = g * (target[static_cast<Index>(k)] - (at(br.from) - at(br.to)));
        const Index a = br.from, c = br.to;
        if (a >= 0) { K(a, a) += g; r[a] += e; }
        if (c >= 0) { K(c, c) += g; r[c] -= e; }
        if (a >= 0 && c >= 0) { K(a, c) -= g; K(c, a) -= g; }
    }
    if (!K.allFinite() || !r.allFinite()) return std::nullopt;
    // the least-norm change: nodes nothing above reaches stay where they are
    const Vector d = K.completeOrthogonalDecomposition().solve(r);
    const Real scale = std::max({r.lpNorm<Eigen::Infinity>(), xn.head(nn).lpNorm<Eigen::Infinity>(),
                                 Real{1}});
    if (!d.allFinite() || (K * d - r).lpNorm<Eigen::Infinity>() > Real{1e-9} * scale) {
        return std::nullopt;   // the constraints contradict each other
    }
    auto dv = [&](Index nd) { return nd >= 0 ? d[nd] : Real{0}; };
    for (Index h = 0; h < n_held; ++h) {
        if (std::abs(dv(held(h, 0)) - dv(held(h, 1))) > Real{1e-9} * scale) return std::nullopt;
    }
    // a charge through an ideal ON branch-form element is the first step's
    // impulsive re-initialisation, recorded there (`reinit_records`, sample 1)
    // from the declared row: row 0 keeps it, so the record and the samples agree
    for (Index k = 0; k < n_ideal; ++k) {
        if (std::abs(d[ideal_on[k]]) > Real{1e-9} * scale) return std::nullopt;
    }
    Vector y = xn;
    y.head(nn) += d.head(nn);
    return y;
}

}  // namespace pulsim::pwl
