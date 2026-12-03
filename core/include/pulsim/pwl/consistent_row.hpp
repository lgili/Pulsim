#pragma once

// =============================================================================
// Pulsim — the stored start row of a fixed / variable-step run
// =============================================================================
//
// The engines integrate from the start vector as given (the builder's ICs,
// a zero start or `initial_state=`), whose algebraic entries (the node
// voltages no capacitor holds, the branch currents of sources) are whatever
// the vector holds. `consistent_start_row` returns the row the run STORES
// at t_start instead: the differential part held, the algebraic part solved,
// as the exact engine's row 0 (`recover_full` under the start mode):
//   * each capacitor holds v_from − v_to (a voltage source, its current a
//     new unknown), each inductor its current (the branch row i = i0);
//   * sources at t_start, every switch / diode under `mask` (the mode the
//     row records), resistors and controlled sources as at DC.
// Directions the equations leave free (an island with no reference, the
// current circulating in a loop of capacitors and sources) keep the given
// values (least-change in x along the kernel). The integration does not
// read this row.
//
// It returns the start vector unchanged when:
//   * a device is not one this linear solve stamps (a Newton device, a
//     machine, a line, a flux node, an external law, a `b_extra_fn`);
//   * the declarations contradict the equations and no charge resolves it
//     (a capacitor loop whose voltages do not add up to its sources' takes
//     the charge the sources' jump pushes through it first,
//     `charge_projected_nodes`; a source loop, a cut set of inductors and
//     current sources keep the given row);
//   * a diode's recorded state does not hold on the solved row (recorded
//     OFF and forward-biased, or ON and reverse-biased);
//   * the system is larger than kMaxUnknowns (a dense solve, once).
// An entry the solve moves by less than kSnap of its block's scale keeps
// its given bits: a consistent start stores the row it was given.

#include "pulsim/numeric/dense.hpp"
#include "pulsim/numeric/types.hpp"
#include "pulsim/pwl/charge_projection.hpp"
#include "pulsim/pwl/dc_assemble.hpp"
#include "pulsim/models/switched_diode.hpp"
#include "pulsim/pwl/device_pool.hpp"
#include "pulsim/sparse/matrix.hpp"
#include "pulsim/topology/graph.hpp"
#include "pulsim/topology/switch_state.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace pulsim::pwl {

[[nodiscard]] inline Vector consistent_start_row(const topology::Graph& graph,
                                                 const DevicePool& pool,
                                                 const topology::SwitchStateMask& mask,
                                                 Real t, const Vector& x0,
                                                 bool has_b_extra_fn) {
    // shortcut: a dense solve; above this size the row keeps the given
    // vector (a sparse rank-revealing solve if large circuits need it).
    constexpr Index kMaxUnknowns = 512;
    constexpr Real kSnap = Real{1e-10};
    const Index n = x0.size();
    if (n == 0 || has_b_extra_fn || !pool.flux_nodes().empty()) return x0;
    using SK = DevicePool::StoredKind;
    std::vector<Index> caps;
    for (Index b = 0; b < graph.num_branches(); ++b) {
        if (graph.branch(b).kind == topology::BranchKind::Nonlinear) return x0;
        if (!pool.is_registered(b)) continue;
        switch (pool.kind_of(b)) {
        case SK::Capacitor:
            caps.push_back(b);
            break;
        case SK::Resistor: case SK::VoltageSource: case SK::Switch:
        case SK::Inductor: case SK::Diode: case SK::CurrentSource:
        case SK::PWMVoltageSource: case SK::SineVoltageSource:
        case SK::PulseVoltageSource: case SK::VCVS: case SK::IdealTransformer:
        case SK::VCCS: case SK::CCCS: case SK::CCVS: case SK::SineCurrentSource:
        case SK::PulseCurrentSource: case SK::PwlCurrentSource:
            break;
        default:
            return x0;
        }
    }
    const Index nc = static_cast<Index>(caps.size());
    const Index N = n + nc;
    if (N > kMaxUnknowns) return x0;

    sparse::Matrix Js;
    Vector b0;
    dc_assemble(graph, pool, mask, Js, b0, t);
    if (Js.rows() != n) return x0;
    DenseMatrix J = DenseMatrix::Zero(N, N);
    J.topLeftCorner(n, n) = DenseMatrix(Js);
    Vector rhs = Vector::Zero(N);
    // dc_assemble's b is the residual's (J·x + b = 0), waveform current sources included
    rhs.head(n) = -b0;
    for (Index b = 0; b < graph.num_branches(); ++b) {
        if (pool.is_registered(b) && pool.kind_of(b) == SK::Inductor) {
            const Index bv = pool.branch_var_id_for_inductor(b, graph);
            J.row(bv).setZero();   // the DC short's row becomes i = i0
            J(bv, bv) = Real{1};
            rhs[bv] = x0[bv];
        }
    }
    for (Index k = 0; k < nc; ++k) {
        const auto& br = graph.branch(caps[static_cast<Size>(k)]);
        const Index c = n + k;
        Real v0 = Real{0};
        if (br.from >= 0) { J(br.from, c) += Real{1}; J(c, br.from) = Real{1}; v0 += x0[br.from]; }
        if (br.to >= 0) { J(br.to, c) -= Real{1}; J(c, br.to) = Real{-1}; v0 -= x0[br.to]; }
        rhs[c] = v0;
    }
    if (!J.allFinite() || !rhs.allFinite()) return x0;

    // the correction d from z0 = [x0; 0], on the equilibrated system
    // (a node reached only through a g_off of 1e-12 S would otherwise
    // read as a zero pivot next to a 1e3 S on-switch)
    Vector z0 = Vector::Zero(N);
    z0.head(n) = x0;
    Vector dr(N), dc(N);
    for (Index i = 0; i < N; ++i) {
        const Real m = J.row(i).lpNorm<Eigen::Infinity>();
        dr[i] = m > Real{0} ? Real{1} / m : Real{1};
    }
    const DenseMatrix Jr = dr.asDiagonal() * J;
    for (Index j = 0; j < N; ++j) {
        const Real m = Jr.col(j).lpNorm<Eigen::Infinity>();
        dc[j] = m > Real{0} ? Real{1} / m : Real{1};
    }
    const DenseMatrix Js2 = Jr * dc.asDiagonal();
    const Eigen::FullPivLU<DenseMatrix> lu(Js2);
    Vector u;
    const auto solve = [&](const Vector& rh) {
        const Vector rr = dr.asDiagonal() * (rh - J * z0);
        u = lu.solve(rr);
        const Real r_scale = std::max({(dr.asDiagonal() * rh).lpNorm<Eigen::Infinity>(),
                                       (Jr * z0).lpNorm<Eigen::Infinity>(), Real{1e-300}});
        return u.allFinite() &&
               (Js2 * u - rr).lpNorm<Eigen::Infinity>() <= Real{1e-9} * r_scale;
    };
    if (!solve(rhs)) {
        // the capacitors' voltages do not add up to the sources at t (a
        // waveform or DC source onto declared capacitors, the zero start):
        // they take the charge the source's jump pushes through them, as the
        // first step shares it and the exact engine projects its start
        const auto y = charge_projected_nodes(graph, pool, caps, rhs.tail(nc), x0, t, false);
        if (!y) return x0;
        auto vy = [&](Index nd) { return nd >= 0 ? (*y)[nd] : Real{0}; };
        for (Index k = 0; k < nc; ++k) {
            const auto& br = graph.branch(caps[static_cast<Size>(k)]);
            rhs[n + k] = vy(br.from) - vy(br.to);
        }
        if (!solve(rhs)) return x0;   // contradictions no charge resolves: the given row stands
    }
    Vector d = dc.asDiagonal() * u;
    if (lu.rank() < N) {
        // free directions: the least change of x along the kernel
        const DenseMatrix K = dc.asDiagonal() * lu.kernel();
        Vector y;
        // a capacitor an ON switch or diode shorts (a C_oss) is a mode the
        // exact engine discharges at t; held here, its loop's d/dt is that
        // discharge (the LLC's 2e5 A through its source): least change
        bool shorted = false;
        {
            Size sw = 0;
            for (Index b = 0; b < graph.num_branches() && !shorted; ++b) {
                const auto& br = graph.branch(b);
                if (br.kind != topology::BranchKind::Switch) continue;
                if (!mask.get(sw++)) continue;
                for (const Index c : caps) {
                    const auto& bc = graph.branch(c);
                    if ((bc.from == br.from && bc.to == br.to) ||
                        (bc.from == br.to && bc.to == br.from)) {
                        shorted = true;
                        break;
                    }
                }
            }
        }
        if (nc == 0 || shorted ||
            K.bottomRows(nc).lpNorm<Eigen::Infinity>() <= Real{1e-12} * K.lpNorm<Eigen::Infinity>()) {
            y = K.topRows(n).completeOrthogonalDecomposition().solve(-d.head(n));
        } else {
            // a current circulating in a loop of capacitors and voltage
            // sources: its value is the loop's d/dt KVL, Σ ±i_k/C_k = 0,
            // the stationarity of the least Σ i_k²·(Cmax/C_k) (the exact
            // engine's source current); the sources' currents follow it.
            // shortcut: a waveform source's slope at t is taken as 0.
            Real cmax = Real{0};
            for (const Index b : caps) cmax = std::max(cmax, pool.capacitor_params(b).C);
            Vector w = Vector::Ones(N);
            for (Index b = 0; b < graph.num_branches(); ++b) {
                if (!pool.is_registered(b)) continue;
                switch (pool.kind_of(b)) {
                case SK::VoltageSource: case SK::PWMVoltageSource: case SK::SineVoltageSource:
                case SK::PulseVoltageSource:
                    w[pool.branch_var_id_for_source(b, graph)] = Real{1e-6};
                    break;
                default: break;
                }
            }
            for (Index k = 0; k < nc; ++k) {
                w[n + k] = std::sqrt(cmax / pool.capacitor_params(caps[static_cast<Size>(k)]).C);
            }
            y = (w.asDiagonal() * K).completeOrthogonalDecomposition().solve(-(w.asDiagonal() * d));
        }
        d += K * y;
        if (!d.allFinite()) return x0;
    }
    Vector x = x0;
    const Index nn = graph.num_nodes();
    Real sv = Real{0}, si = Real{0};
    for (Index i = 0; i < n; ++i) {
        const Real s = std::max(std::abs(x0[i]), std::abs(x0[i] + d[i]));
        (i < nn ? sv : si) = std::max(i < nn ? sv : si, s);
    }
    // the recorded mode must hold on the solved row: a diode recorded OFF
    // forward-biased (the rectifier of a start whose output inductor
    // carries current: its node then solves to -1e10 V through g_off), or
    // recorded ON reverse-biased, leaves the given row (the mode is the
    // first step's decision, not this row's)
    {
        const Real band = Real{1e-6} * std::max(sv, Real{1});
        auto v_at = [&](Index node) { return node >= 0 ? x0[node] + d[node] : Real{0}; };
        Size sw = 0;
        for (Index b = 0; b < graph.num_branches(); ++b) {
            const auto& br = graph.branch(b);
            if (br.kind != topology::BranchKind::Switch) continue;
            const Size k = sw++;
            if (!pool.is_registered(b) || pool.kind_of(b) != SK::Diode) continue;
            const auto& p = pool.diode_params(b);
            if (p.gate != models::SwitchedDiode::Gate::None) continue;   // a gate decides it
            const Real v = v_at(br.from) - v_at(br.to);
            if (mask.get(k) ? v < p.V_f - band
                            : v > models::SwitchedDiode::turn_on_voltage(p) + band) {
                return x0;
            }
        }
    }
    for (Index i = 0; i < n; ++i) {
        if (std::abs(d[i]) > kSnap * (i < nn ? sv : si)) x[i] = x0[i] + d[i];
    }
    return x;
}

}  // namespace pulsim::pwl
