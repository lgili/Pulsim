#pragma once

// =============================================================================
// Pulsim — the terminal voltage and current of a PWL switch / diode under
// its stamped mode: ONE law, read by the in-kernel loss tracker
// (solver/loss_tracker.hpp) and by the in-loop recorders
// (record/loop_feed.hpp).
// =============================================================================
//
//   v = v(from) − v(to)
//   i = x[var]                         branch form (a current column)
//     = g_on·(v − V_f)  /  g_off·v     conductance-form diode, ON / OFF
//     = g_on·v          /  g_off·v     conductance-form switch
// `bit` is the device's bit in the switch-state mask (switch branches in
// graph order, diodes included).

#include "pulsim/numeric/types.hpp"
#include "pulsim/pwl/device_pool.hpp"
#include "pulsim/stamping/branch_coord.hpp"
#include "pulsim/topology/graph.hpp"
#include "pulsim/topology/switch_state.hpp"

#include <tuple>

namespace pulsim::pwl {

struct PwlBranchLaw {
    Index from = -1, to = -1, var = -1;
    long bit = -1;
    bool diode = false;
    Real g_on = 1, g_off = 0, v_f = 0;

    /// `branch` must be a PWL switch or diode (StoredKind Switch / Diode).
    [[nodiscard]] static PwlBranchLaw of(const topology::Graph& graph, const DevicePool& pool,
                                         Index branch) {
        PwlBranchLaw d;
        const auto& br = graph.branch(branch);
        d.from = br.from;
        d.to = br.to;
        d.var = pool.branch_var_id_for_switch(branch, graph);
        d.diode = pool.kind_of(branch) == DevicePool::StoredKind::Diode;
        if (d.diode) {
            const auto& p = pool.diode_params(branch);
            d.g_on = p.g_on;
            d.g_off = p.g_off;
            d.v_f = p.V_f;
        } else {
            d.g_on = pool.switch_g_on(branch);
            d.g_off = pool.switch_g_off(branch);
        }
        long bit = 0;
        for (Index b = 0; b < branch; ++b) {
            if (graph.branch(b).kind == topology::BranchKind::Switch) ++bit;
        }
        d.bit = bit;
        return d;
    }

    [[nodiscard]] bool on(const topology::SwitchStateMask& m) const {
        return m.get(static_cast<Size>(bit));
    }
    [[nodiscard]] Real v(const Vector& x) const {
        return stamping::read_node_voltage(x, from) - stamping::read_node_voltage(x, to);
    }
    [[nodiscard]] Real i(const Vector& x, bool is_on) const {
        if (var >= 0) return x[var];
        const Real vd = v(x);
        if (diode) return is_on ? g_on * (vd - v_f) : g_off * vd;
        return vd * (is_on ? g_on : g_off);
    }
};

/// add-unified-device-interface 9.2: the branch current of `res.i` (INTO
/// `from` for a resistor, switch, diode, gyrator port; OUT of `n_pos` for a
/// current source, VCCS, CCCS, as their builders document) of a branch
/// whose law is a function of the stored state, the stored mask and t alone
/// (the stamp the solver used): PWL switch / diode (PwlBranchLaw), resistor
/// v/R, constant / waveform current source, VCCS g_m·v_c, CCCS β·i_c,
/// gyrator (port 1: g·v_2; the branch, port 2: −g·v_1). `of` returns false
/// for any other kind.
struct LinearBranchLaw {
    using SK = DevicePool::StoredKind;
    SK kind = SK::Resistor;
    PwlBranchLaw pwl{};
    Index from = -1, to = -1, cp = -1, cn = -1, col = -1, branch = -1;
    Real k = 0;
    const DevicePool* pool = nullptr;

    [[nodiscard]] static bool of(const topology::Graph& graph, const DevicePool& pool,
                                 Index branch, int port, LinearBranchLaw& d) {
        if (branch < 0 || branch >= graph.num_branches() || !pool.is_registered(branch)) return false;
        d = {};
        d.kind = pool.kind_of(branch);
        d.branch = branch;
        d.pool = &pool;
        d.from = graph.branch(branch).from;
        d.to = graph.branch(branch).to;
        switch (d.kind) {
        case SK::Switch:
        case SK::Diode: d.pwl = PwlBranchLaw::of(graph, pool, branch); return true;
        // R as the fields report it (1/G): v / R is the in-loop recorders'
        // reading bit for bit (G·v differs by an ulp)
        case SK::Resistor: d.k = Real{1} / pool.resistor_params(branch).G; return true;
        case SK::CurrentSource: d.k = pool.current_source_params(branch).I; return true;
        case SK::SineCurrentSource:
        case SK::PulseCurrentSource:
        case SK::PwlCurrentSource: return true;
        case SK::VCCS:
            d.k = pool.vccs_params(branch).gm;
            std::tie(d.cp, d.cn) = pool.control_nodes(branch);
            return true;
        case SK::CCCS:
            d.k = pool.cccs_params(branch).gain;
            d.col = pool.control_column(branch, graph);
            return true;
        case SK::Gyrator:
            d.k = pool.gyrator_params(branch).g;
            if (port == 1) {
                d.cp = d.from;   // i_1 = g·v_2: v_2 across the branch
                d.cn = d.to;
            } else {
                d.k = -d.k;      // i_2 = −g·v_1
                std::tie(d.cp, d.cn) = pool.control_nodes(branch);
            }
            return true;
        default: return false;
        }
    }

    [[nodiscard]] Real i(const Vector& x, bool is_on, Real t) const {
        using stamping::read_node_voltage;
        switch (kind) {
        case SK::Switch:
        case SK::Diode: return pwl.i(x, is_on);
        case SK::Resistor: return (read_node_voltage(x, from) - read_node_voltage(x, to)) / k;
        case SK::CurrentSource: return k;
        case SK::VCCS:
        case SK::Gyrator: return k * (read_node_voltage(x, cp) - read_node_voltage(x, cn));
        case SK::CCCS: return k * x[col];
        default: return pool->current_waveform_value(branch, t);
        }
    }
};

}  // namespace pulsim::pwl
