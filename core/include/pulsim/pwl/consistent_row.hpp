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
//     new unknown), each inductor its current (the branch row i = i0); a
//     saturable / hysteretic inductor too (dc_assemble's short: its state
//     held, its voltage is the circuit's, so its law is not evaluated);
//   * sources at t_start, every switch / diode under `mask` (the mode the
//     row records), resistors and controlled sources as at DC;
//   * the static Newton laws (Shockley / PWL-Newton diode, level-1 MOSFET,
//     level-1 IGBT without tail) through `nl` (the engine's static refresh
//     chain): a damped Newton solve, its converged linearisation then
//     solved as the linear case.
// A free diode (no gate) whose recorded state does not hold on the solved
// row (recorded OFF and forward-biased, or ON and reverse-biased) is
// re-decided and the row solved again (at most kMaxModes modes); the mode
// the row is solved under is returned in `row_mask` (the run's own first
// step still decides from the given vector; no `row_mask`: the recorded
// mode only).
// Directions the equations leave free (an island with no reference, the
// current circulating in a loop of capacitors and sources) keep the given
// values (least-change in x along the kernel). The integration starts from
// the given vector; a first step from a row that re-decided a diode reads
// this row's inductor voltages at that diode's nodes as their rates.
//
// It returns the start vector unchanged when:
//   * a device is not one this solve stamps (a stateful Newton device: a
//     nonlinear capacitor, a Lauritzen diode, an IGBT tail; a machine, a
//     line, a flux node, an external law, a `b_extra_fn`);
//   * the Newton solve does not converge in kMaxNewton iterations over
//     every mode tried (`nl_failed` is set);
//   * the declarations contradict the equations and no charge resolves it
//     (a capacitor loop whose voltages do not add up to its sources' takes
//     the charge the sources' jump pushes through it first,
//     `charge_projected_nodes`; a source loop, a cut set of inductors and
//     current sources keep the given row);
//   * no mode within kMaxModes holds on its solved row;
//   * the system is larger than kMaxUnknowns (a dense solve, once).
// An entry the solve moves by less than kSnap of its block's scale keeps
// its given bits: a consistent start stores the row it was given.

#include "pulsim/numeric/dense.hpp"
#include "pulsim/numeric/types.hpp"
#include "pulsim/pwl/charge_projection.hpp"
#include "pulsim/pwl/dc_assemble.hpp"
#include "pulsim/models/switched_diode.hpp"
#include "pulsim/pwl/device_pool.hpp"
#include "pulsim/pwl/nonlinear_solve.hpp"
#include "pulsim/sparse/matrix.hpp"
#include "pulsim/topology/graph.hpp"
#include "pulsim/topology/switch_state.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <limits>
#include <vector>

namespace pulsim::pwl {

[[nodiscard]] inline Vector consistent_start_row(const topology::Graph& graph,
                                                 const DevicePool& pool,
                                                 const topology::SwitchStateMask& mask,
                                                 Real t, const Vector& x0,
                                                 bool has_b_extra_fn,
                                                 topology::SwitchStateMask* row_mask = nullptr,
                                                 const NonlinearRefreshFn* nl = nullptr,
                                                 bool* nl_failed = nullptr,
                                                 Vector* cap_i = nullptr) {
    // `cap_i` (set only when the row is solved): per branch, a capacitor's
    // current at the solved row (from -> to, the one that closes KCL
    // there); NaN on every other branch
    // shortcut: a dense solve; above this size the row keeps the given
    // vector (a sparse rank-revealing solve if large circuits need it).
    constexpr Index kMaxUnknowns = 512;
    constexpr Real kSnap = Real{1e-10};
    const Index n = x0.size();
    if (n == 0 || has_b_extra_fn || !pool.flux_nodes().empty()) return x0;
    using SK = DevicePool::StoredKind;
    std::vector<Index> caps;
    bool newton = false;
    for (Index b = 0; b < graph.num_branches(); ++b) {
        if (!pool.is_registered(b)) {
            if (graph.branch(b).kind == topology::BranchKind::Nonlinear) return x0;
            continue;
        }
        switch (pool.kind_of(b)) {
        case SK::Capacitor:
            caps.push_back(b);
            break;
        case SK::NonlinearDiode: case SK::ShockleyDiode: case SK::MosfetLevel1:
            // a static law (no state of its own): the row's Newton solve below
            if (nl == nullptr || !*nl) return x0;
            newton = true;
            break;
        case SK::IgbtLevel1:
            if (nl == nullptr || !*nl || pool.igbt_has_tail(b)) return x0;   // the tail charge is a state
            newton = true;
            break;
        case SK::Resistor: case SK::VoltageSource: case SK::Switch:
        case SK::Inductor: case SK::SaturableInductor:   // its current held: no law needed
        case SK::Diode: case SK::CurrentSource:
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

    // the mode the row is solved under: the recorded one, its free diodes
    // re-decided on the solved row until the row holds them (below)
    topology::SwitchStateMask mode = mask;
    constexpr int kMaxModes = 16;
    constexpr int kMaxNewton = 300;   // Newton iterations over every mode tried
    int newton_iters = 0;
    for (int pass = 0;; ++pass) {
        sparse::Matrix Js;
        Vector b0;
        dc_assemble(graph, pool, mode, Js, b0, t);
        if (Js.rows() != n) return x0;
        DenseMatrix J = DenseMatrix::Zero(N, N);
        J.topLeftCorner(n, n) = DenseMatrix(Js);
        Vector rhs = Vector::Zero(N);
        // dc_assemble's b is the residual's (J·x + b = 0), waveform current sources included
        rhs.head(n) = -b0;
        for (Index b = 0; b < graph.num_branches(); ++b) {
            if (pool.is_registered(b) &&
                (pool.kind_of(b) == SK::Inductor || pool.kind_of(b) == SK::SaturableInductor)) {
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
        if (newton) {
            // the static Newton laws: solved with the differential states
            // held (damped Newton, least-norm steps, an iteration budget
            // over every mode tried); J and rhs become the converged
            // linearisation, whose solve below is that point. No
            // convergence: the given row stands (`nl_failed`).
            const auto fail = [&] { if (nl_failed != nullptr) *nl_failed = true; return x0; };
            try {
                sparse::Matrix Jnl(n, n);
                Vector fnl = Vector::Zero(n);
                Vector z = Vector::Zero(N);
                z.head(n) = x0;
                Vector w(N);   // row scale of the linear part (1 on a row only a law stamps)
                for (Index i = 0; i < N; ++i) {
                    const Real r = J.row(i).lpNorm<Eigen::Infinity>();
                    w[i] = r > Real{0} ? Real{1} / r : Real{1};
                }
                const auto residual = [&](const Vector& zz, Vector& F) {
                    (void)(*nl)(zz.head(n), Jnl, fnl, graph, pool);
                    F = J * zz - rhs;
                    F.head(n) += fnl;
                    return F.allFinite() ? (w.asDiagonal() * F).lpNorm<Eigen::Infinity>()
                                         : std::numeric_limits<Real>::infinity();
                };
                Vector F(N), Ft(N);
                Real res = residual(z, F);
                bool projected = false;
                for (bool converged = false; !converged;) {
                    if (newton_iters++ >= kMaxNewton || !std::isfinite(res)) return fail();
                    DenseMatrix Jt = J;
                    Jt.topLeftCorner(n, n) += DenseMatrix(Jnl);
                    if (!Jt.allFinite()) return fail();
                    const DenseMatrix Jw = w.asDiagonal() * Jt;
                    const Vector dz = Jw.completeOrthogonalDecomposition().solve(-(w.asDiagonal() * F));
                    if (!dz.allFinite()) return fail();
                    Real alpha = Real{1};
                    Vector zt = z + dz;
                    Real rt = residual(zt, Ft);
                    for (int h = 0; h < 30 && !(rt < res || rt <= Real{1e-14}); ++h) {
                        alpha *= Real{0.5};
                        zt = z + alpha * dz;
                        rt = residual(zt, Ft);
                    }
                    if (!std::isfinite(rt)) return fail();
                    if (!(rt < res) && res > Real{1e-8} && !projected) {
                        // no descent off a residual no law explains: the held
                        // capacitor voltages contradict the sources (a source
                        // onto an uncharged capacitor). They take the charge
                        // share, as the linear solve below does, and Newton
                        // restarts from the given row.
                        projected = true;
                        const auto y = charge_projected_nodes(graph, pool, caps, rhs.tail(nc), x0, t,
                                                              false, &mode);
                        if (!y) return x0;   // the share refused: not a Newton failure
                        for (Index k = 0; k < nc; ++k) {
                            const auto& br = graph.branch(caps[static_cast<Size>(k)]);
                            rhs[n + k] = (br.from >= 0 ? (*y)[br.from] : Real{0}) -
                                         (br.to >= 0 ? (*y)[br.to] : Real{0});
                        }
                        z.head(n) = x0;
                        z.tail(nc).setZero();
                        res = residual(z, F);
                        continue;
                    }
                    const Real step = (alpha * dz).cwiseAbs().cwiseQuotient(
                        z.cwiseAbs().cwiseMax(Real{1})).maxCoeff();
                    z = zt;
                    F = Ft;
                    res = rt;
                    converged = res <= Real{1e-12} || (step <= Real{1e-12} && res <= Real{1e-8});
                }
                // the converged point's linearisation: J·z + Jnl·(x − x*) + f(x*) = rhs
                (void)(*nl)(z.head(n), Jnl, fnl, graph, pool);
                const DenseMatrix Jd(Jnl);
                J.topLeftCorner(n, n) += Jd;
                rhs.head(n) += Jd * z.head(n) - fnl;
                if (!J.allFinite() || !rhs.allFinite()) return fail();
            } catch (const std::exception&) {
                return fail();
            }
        }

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
            const auto y = charge_projected_nodes(graph, pool, caps, rhs.tail(nc), x0, t, false, &mode);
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
            DenseMatrix K = dc.asDiagonal() * lu.kernel();
            // a capacitor an ON switch or diode shorts (a C_oss) is a mode the
            // exact engine discharges at t; held here, its loop's d/dt is that
            // discharge (the LLC's 2e5 A through its source): least change
            bool shorted = false;
            {
                Size sw = 0;
                for (Index b = 0; b < graph.num_branches() && !shorted; ++b) {
                    const auto& br = graph.branch(b);
                    if (br.kind != topology::BranchKind::Switch) continue;
                    if (!mode.get(sw++)) continue;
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
            {
                // a node reached only through inductors and current sources
                // (held currents leave it no equation): its voltage is the
                // d/dt of the equations the held currents enter, Wᵀ·J_L·di/dt
                // = 0 with Wᵀ·J = 0 on every other unknown and di_k/dt =
                // v_k/L_k (the cut's d/dt KCL; the exact engine's start). A
                // saturable inductor's di/dt is v/L(i0), its incremental
                // inductance at the held current; a hysteretic or coupled
                // one's is left free (its column joins J's), so the nodes it
                // decides keep the least change below, as do the directions
                // the equations leave free.
                std::vector<char> lcol(static_cast<Size>(N), 0);   // 1 plain, 2 other inductor
                std::vector<std::pair<Index, Real>> plain;           // (branch, L at i0)
                for (Index b = 0; b < graph.num_branches(); ++b) {
                    if (!pool.is_registered(b)) continue;
                    const auto k = pool.kind_of(b);
                    if (k != SK::Inductor && k != SK::SaturableInductor) continue;
                    const Index bv = pool.branch_var_id_for_inductor(b, graph);
                    Real Lb = Real{0};
                    if (k == SK::Inductor) {
                        Lb = pool.inductor_params(b).L;
                    } else if (const auto& sp = pool.saturable_inductor_params(b); !sp.ja) {
                        Lb = models::SaturableInductor::inductance(x0[bv], sp);
                    }
                    bool coupled = !(Lb > Real{0}) || !std::isfinite(Lb);
                    for (const auto& tc : pool.transformer_couplings()) {
                        coupled = coupled || b == tc.primary_branch_id || b == tc.secondary_branch_id;
                    }
                    lcol[static_cast<Size>(bv)] = coupled ? 2 : 1;
                    if (!coupled) plain.emplace_back(b, Lb);
                }
                std::vector<Index> R, C;
                for (Index i = 0; i < N; ++i) {
                    if (lcol[static_cast<Size>(i)] == 0) R.push_back(i);
                    if (lcol[static_cast<Size>(i)] != 1) C.push_back(i);
                }
                const Index m = static_cast<Index>(plain.size());
                if (m > 0 && !R.empty()) {
                    DenseMatrix Jrc(static_cast<Index>(R.size()), static_cast<Index>(C.size()));
                    for (Index i = 0; i < Jrc.rows(); ++i) {
                        for (Index j = 0; j < Jrc.cols(); ++j) {
                            Jrc(i, j) = Js2(R[static_cast<Size>(i)], C[static_cast<Size>(j)]);
                        }
                    }
                    const Eigen::FullPivLU<DenseMatrix> lw(Jrc.transpose());
                    if (lw.rank() < Jrc.rows()) {
                        DenseMatrix W = lw.kernel();   // left kernel, equilibrated rows
                        for (Index i = 0; i < W.rows(); ++i) W.row(i) *= dr[R[static_cast<Size>(i)]];
                        DenseMatrix G = DenseMatrix::Zero(W.cols(), N);   // Wᵀ·J_L·L⁻¹·E
                        for (Index k = 0; k < m; ++k) {
                            const auto [b, Lb] = plain[static_cast<Size>(k)];
                            const Index bv = pool.branch_var_id_for_inductor(b, graph);
                            Vector wj(W.cols());
                            for (Index q = 0; q < W.cols(); ++q) {
                                Real s = Real{0};
                                for (Index i = 0; i < W.rows(); ++i) s += W(i, q) * J(R[static_cast<Size>(i)], bv);
                                wj[q] = s / Lb;
                            }
                            const auto& br = graph.branch(b);
                            if (br.from >= 0) G.col(br.from) += wj;
                            if (br.to >= 0) G.col(br.to) -= wj;
                        }
                        // a held capacitor voltage's row moves at i_C/C (its current is an
                        // unknown); not with a shorted C_oss, whose discharge is no rate
                        for (Index i = 0; i < W.rows() && !shorted; ++i) {
                            const Index c = R[static_cast<Size>(i)];
                            if (c >= n) G.col(c) -= W.row(i).transpose() / pool.capacitor_params(caps[static_cast<Size>(c - n)]).C;
                        }
                        // the sources' slope at t (a sine or table current source into the cut):
                        // forward differences over δ, δ/2, δ/4, δ/8. A smooth source's differences
                        // shrink by half per halving; an edge or corner within δ breaks that at
                        // some halving, and the cut keeps the given row (its slope is not one
                        // number there). Spreads below the differences' round-off count as smooth.
                        Vector sw = Vector::Zero(W.cols());
                        bool slope_ok = true;
                        {
                            constexpr Real kDt = Real{1e-10};
                            constexpr int kPts = 4;
                            sparse::Matrix Jt;
                            std::array<Vector, kPts> w;
                            Real wsum = Real{0};   // the largest Σ|W| of a cut equation
                            for (Index q = 0; q < W.cols(); ++q) {
                                Real sq = Real{0};
                                for (Index i = 0; i < W.rows(); ++i) {
                                    if (R[static_cast<Size>(i)] < n) sq += std::abs(W(i, q));
                                }
                                wsum = std::max(wsum, sq);
                            }
                            Real h_min = kDt;
                            for (int j = 0; j < kPts && slope_ok; ++j) {
                                const Real tj = t + kDt / Real(1 << j);
                                Vector bj;
                                dc_assemble(graph, pool, mode, Jt, bj, tj);
                                if (bj.size() != n || !(tj > t)) { slope_ok = false; break; }
                                h_min = tj - t;
                                const Vector sj = (b0 - bj) / h_min;   // rhs = -b: its slope is -b'
                                w[static_cast<Size>(j)] = Vector::Zero(W.cols());
                                for (Index i = 0; i < W.rows(); ++i) {
                                    const Index r = R[static_cast<Size>(i)];
                                    if (r < n) w[static_cast<Size>(j)] += W.row(i).transpose() * sj[r];
                                }
                            }
                            if (slope_ok) {
                                const Real nf = Real{16} * std::numeric_limits<Real>::epsilon() *
                                                b0.lpNorm<Eigen::Infinity>() * wsum / h_min;
                                const auto nrm = [](const Vector& v) { return v.lpNorm<Eigen::Infinity>(); };
                                std::array<Vector, kPts - 1> dd;
                                for (int j = 0; j + 1 < kPts; ++j) {
                                    dd[static_cast<Size>(j)] = w[static_cast<Size>(j)] - w[static_cast<Size>(j + 1)];
                                }
                                bool halves = true;
                                for (int j = 0; j + 2 < kPts; ++j) {
                                    const Vector& da = dd[static_cast<Size>(j)];
                                    halves = halves && nrm(dd[static_cast<Size>(j + 1)] - da / Real{2}) <=
                                                           Real{0.1} * nrm(da) + nf;
                                }
                                slope_ok = nrm(dd[0]) <= Real{1e-3} * nrm(w[1]) + nf || halves;
                                sw = Real{2} * w[kPts - 1] - w[kPts - 2];   // Richardson: O(δ²)
                            }
                        }
                        Vector kn(K.cols());
                        for (Index j = 0; j < K.cols(); ++j) kn[j] = Real{1} / K.col(j).lpNorm<Eigen::Infinity>();
                        const DenseMatrix Kn = K * kn.asDiagonal();
                        const DenseMatrix M = G * Kn;
                        if (slope_ok && M.lpNorm<Eigen::Infinity>() > Real{1e-9} * G.lpNorm<Eigen::Infinity>()) {
                            Vector z0n = Vector::Zero(N);
                            z0n.head(n) = x0;
                            Eigen::CompleteOrthogonalDecomposition<DenseMatrix> cod(M);
                            cod.setThreshold(Real{1e-9});
                            const Vector y1 = cod.solve(sw - G * (z0n + d));
                            if (!y1.allFinite()) return x0;
                            d += Kn * y1;
                            Eigen::FullPivLU<DenseMatrix> la(M);   // what the equations leave free
                            la.setThreshold(Real{1e-9});
                            if (la.rank() == Kn.cols()) {
                                K.resize(N, 0);
                            } else {
                                K = Kn * la.kernel();
                            }
                        }
                    }
                }
            }
            if (K.cols() > 0) {
                Vector y;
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
            }
            if (!d.allFinite()) return x0;
        }
        Vector x = x0;
        const Index nn = graph.num_nodes();
        Real sv = Real{0}, si = Real{0};
        for (Index i = 0; i < n; ++i) {
            const Real s = std::max(std::abs(x0[i]), std::abs(x0[i] + d[i]));
            (i < nn ? sv : si) = std::max(i < nn ? sv : si, s);
        }
        // the mode must hold on the solved row. A diode recorded OFF and
        // forward-biased (the rectifier of a start whose output inductor
        // carries current: its node then solves to -1e10 V through g_off), or
        // recorded ON and reverse-biased, is re-decided and the row solved
        // again, as the exact engine decides its start mode; the run's own
        // first step still decides from the given vector. No mode that holds
        // within kMaxModes solves: the given row stands.
        bool held = true;
        {
            const Real band = Real{1e-6} * std::max(sv, Real{1});
            auto v_at = [&](Index node) { return node >= 0 ? x0[node] + d[node] : Real{0}; };
            topology::SwitchStateMask next = mode;
            Size sw = 0;
            for (Index b = 0; b < graph.num_branches(); ++b) {
                const auto& br = graph.branch(b);
                if (br.kind != topology::BranchKind::Switch) continue;
                const Size k = sw++;
                if (!pool.is_registered(b) || pool.kind_of(b) != SK::Diode) continue;
                const auto& p = pool.diode_params(b);
                if (p.gate != models::SwitchedDiode::Gate::None) continue;   // a gate decides it
                const Real v = v_at(br.from) - v_at(br.to);
                if (mode.get(k) ? v < p.V_f - band
                             : v > models::SwitchedDiode::turn_on_voltage(p) + band) {
                    next.set(k, !mode.get(k));
                    held = false;
                }
            }
            if (!held) {
                // no `row_mask`: the recorded mode or nothing
                if (row_mask == nullptr || pass + 1 >= kMaxModes) return x0;
                mode = next;
            }
        }
        if (!held) continue;
        for (Index i = 0; i < n; ++i) {
            if (std::abs(d[i]) > kSnap * (i < nn ? sv : si)) x[i] = x0[i] + d[i];
        }
        if (row_mask != nullptr) *row_mask = mode;
        if (cap_i != nullptr) {
            cap_i->setConstant(graph.num_branches(), std::numeric_limits<Real>::quiet_NaN());
            for (Index k = 0; k < nc; ++k) (*cap_i)[caps[static_cast<Size>(k)]] = d[n + k];
        }
        return x;
    }
}

}  // namespace pulsim::pwl
