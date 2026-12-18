#pragma once

// =============================================================================
// Pulsim — natural diode commutation as a complementarity problem
// =============================================================================
//
// add-complementarity-mode-selection, tasks 2 and 3 (design D1-D5, D8).
//
// Every PWL diode is an ideal element in series with V_f and R_on, with
// the leak g_off from anode to cathode (D1):
//
//     0 <= i_d  ⟂  w = V_f + R_on·i_d − v_ak >= 0,   i_term = i_d + g_off·v_ak
//
// At an event the diode ports of the backward-Euler companion network of
// a step h_e (state held) obey an affine relation; the mode right after
// the event is the solution of ONE linear complementarity problem on it
// (D2). This header holds the three dense, engine-free pieces:
//
//   * LemkeSolver   — Lemke's complementary pivoting, covering vector 1,
//                     lexicographic ratio test (D4). Finite for every LCP;
//                     on a copositive-plus (PSD) matrix a secondary ray
//                     proves that no solution exists (D3). A line-by-line
//                     port of the prototype (probes/lcp_core.py::lemke),
//                     including its tie tolerances, so pivot counts match.
//                     No heap allocation per call once the size is seen.
//   * enumerate_lcp — the 2^k oracle / non-passive fallback (D3), k <= 12.
//   * ModeSelector  — the port LCP in the previous mode's ("hybrid")
//                     coordinates from the k-port (Z, u) of the previous
//                     mode's own companion network, circuit-scale
//                     tolerances, tie widening (D5), hysteresis ports (D8).
//
// The engine supplies (Z, u) through its own factor (see
// NativeCircuitBuilderAdapter::diode_port_problem): u are the port
// voltages of the previous mode's companion solution, Z the driving-point
// matrix of that network (v = u − Z·e for a current e drawn from each
// anode into its cathode by an external element).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

#include <Eigen/Dense>

#include "pulsim/numeric/dense.hpp"
#include "pulsim/numeric/types.hpp"

namespace pulsim::events {

enum class LcpStatus : int {
    Trivial = 0,       // q >= 0: z = 0 (the previous mode is consistent)
    Solution = 1,
    SecondaryRay = 2,  // no solution on a copositive-plus matrix
    PivotCap = 3,      // bug trap; lexicographic Lemke is finite
    Unenumerable = 4,  // non-passive, secondary ray, more than 12 free ports (D3)
};

[[nodiscard]] inline const char* to_string(LcpStatus s) noexcept {
    switch (s) {
    case LcpStatus::Trivial: return "trivial";
    case LcpStatus::Solution: return "solution";
    case LcpStatus::SecondaryRay: return "secondary ray";
    case LcpStatus::PivotCap: return "pivot cap (bug)";
    case LcpStatus::Unenumerable: return "secondary ray on a non-passive problem above 12 ports";
    }
    return "?";
}

struct LcpOutcome {
    LcpStatus status = LcpStatus::Trivial;
    int pivots = 0;
};

/// Lemke's method with the lexicographic ratio test: solve
/// w = M·z + q, z, w >= 0, zᵀw = 0.
class LemkeSolver {
public:
    LcpOutcome solve(const DenseMatrix& M, const Vector& q, Vector& z,
                     Vector& w) {
        using EI = Eigen::Index;
        const EI n = q.size();
        z.setZero(n);
        if (n == 0 || q.minCoeff() >= Real{0}) {
            w = q;
            return {LcpStatus::Trivial, 0};
        }
        const int max_pivots = 10 * static_cast<int>((n + 1) * (n + 1));
        // tableau columns: w (0..n-1), z (n..2n-1), z0 (2n)
        T_.resize(n, 2 * n + 1);
        T_.leftCols(n).setIdentity();
        T_.middleCols(n, n) = -M;
        T_.col(2 * n).setConstant(Real{-1});
        b_ = q;
        basis_.resize(static_cast<std::size_t>(n));
        for (EI i = 0; i < n; ++i) basis_[static_cast<std::size_t>(i)] = i;
        key_.resize(n + 1);
        best_.resize(n + 1);
        const Real scale = std::max({Real{1}, M.cwiseAbs().maxCoeff(),
                                     q.cwiseAbs().maxCoeff()});

        // first pivot: z0 enters; the lexicographically smallest row of
        // (b_i, B⁻¹_i) among the minimum b leaves
        EI col = 2 * n;
        const Real m = b_.minCoeff();
        EI r = -1;
        for (EI i = 0; i < n; ++i) {
            if (b_[i] > m + Real{1e-14} * scale) continue;
            if (r < 0) { r = i; continue; }
            for (EI c = 0; c <= n; ++c) {
                const Real d = row_key_raw_(i, c) - row_key_raw_(r, c);
                if (std::abs(d) > Real{1e-14}) {
                    if (d < 0) r = i;
                    break;
                }
            }
        }
        EI leaving = basis_[static_cast<std::size_t>(r)];
        pivot_(r, col);
        basis_[static_cast<std::size_t>(r)] = col;
        int pivots = 1;
        EI entering = leaving < n ? leaving + n : leaving - n;
        while (true) {
            if (pivots > max_pivots) return {LcpStatus::PivotCap, pivots};
            Real dmax = Real{1};
            for (EI i = 0; i < n; ++i) dmax = std::max(dmax, std::abs(T_(i, entering)));
            const Real dtol = Real{1e-12} * dmax;
            Real mr = std::numeric_limits<Real>::infinity();
            bool any = false;
            for (EI i = 0; i < n; ++i) {
                if (T_(i, entering) > dtol) {
                    any = true;
                    mr = std::min(mr, b_[i] / T_(i, entering));
                }
            }
            if (!any) return {LcpStatus::SecondaryRay, pivots};
            // ties of the minimum ratio; z0's row wins, else lexicographic
            EI first_tie = -1, z0_row = -1;
            int n_ties = 0;
            for (EI i = 0; i < n; ++i) {
                if (T_(i, entering) <= dtol) continue;
                const Real ratio = b_[i] / T_(i, entering);
                if (ratio <= mr + Real{1e-13} * (Real{1} + std::abs(mr))) {
                    if (first_tie < 0) first_tie = i;
                    ++n_ties;
                    if (basis_[static_cast<std::size_t>(i)] == 2 * n && z0_row < 0) z0_row = i;
                }
            }
            if (z0_row >= 0) {
                r = z0_row;
            } else if (n_ties == 1) {
                r = first_tie;
            } else {
                r = lexmin_(entering, dtol, mr);
            }
            leaving = basis_[static_cast<std::size_t>(r)];
            pivot_(r, entering);
            basis_[static_cast<std::size_t>(r)] = entering;
            ++pivots;
            if (leaving == 2 * n) break;
            entering = leaving < n ? leaving + n : leaving - n;
        }
        w.setZero(n);
        for (EI i = 0; i < n; ++i) {
            const EI v = basis_[static_cast<std::size_t>(i)];
            if (v < n) w[v] = b_[i];
            else if (v < 2 * n) z[v - n] = b_[i];
        }
        return {LcpStatus::Solution, pivots};
    }

private:
    [[nodiscard]] Real row_key_raw_(Eigen::Index i, Eigen::Index c) const {
        return c == 0 ? b_[i] : T_(i, c - 1);
    }

    void pivot_(Eigen::Index r, Eigen::Index col) {
        const Real p = T_(r, col);
        T_.row(r) /= p;
        b_[r] /= p;
        for (Eigen::Index i = 0; i < T_.rows(); ++i) {
            if (i == r) continue;
            const Real f = T_(i, col);
            if (f != Real{0}) {
                T_.row(i) -= f * T_.row(r);
                b_[i] -= f * b_[r];
            }
        }
        T_.col(col).setZero();
        T_(r, col) = Real{1};
    }

    // lexicographic minimum of (b_i, B⁻¹_i) / d_i over the tied rows
    [[nodiscard]] Eigen::Index lexmin_(Eigen::Index col, Real dtol, Real mr) {
        const Eigen::Index n = T_.rows();
        Eigen::Index bi = -1;
        for (Eigen::Index i = 0; i < n; ++i) {
            const Real d = T_(i, col);
            if (d <= dtol) continue;
            if (b_[i] / d > mr + Real{1e-13} * (Real{1} + std::abs(mr))) continue;
            key_[0] = b_[i] / d;
            for (Eigen::Index c = 0; c < n; ++c) key_[c + 1] = T_(i, c) / d;
            if (bi < 0) { best_ = key_; bi = i; continue; }
            for (Eigen::Index c = 0; c <= n; ++c) {
                const Real dd = key_[c] - best_[c];
                if (std::abs(dd) > Real{1e-13} * (Real{1} + std::abs(best_[c]))) {
                    if (dd < 0) { best_ = key_; bi = i; }
                    break;
                }
            }
        }
        return bi;
    }

    DenseMatrix T_;
    Vector b_, key_, best_;
    std::vector<Eigen::Index> basis_;
};

/// Every complementary solution by the 2^k principal systems (k <= 12):
/// the oracle and the non-passive fallback of D3. Returns the number of
/// solutions; (z, w) is the one with the fewest basic z (fewest flips
/// from the coordinates' own mode), ties by port order.
inline int enumerate_lcp(const DenseMatrix& M, const Vector& q, Vector& z,
                         Vector& w, Real tol = Real{1e-8}) {
    const Eigen::Index k = q.size();
    if (k > 12) return -1;
    const Real sc = std::max(Real{1}, k ? q.cwiseAbs().maxCoeff() : Real{0});
    int count = 0;
    int best_pop = std::numeric_limits<int>::max();
    Vector zc(k), wc(k);
    for (std::uint32_t mask = 0; mask < (1u << k); ++mask) {
        std::vector<Eigen::Index> a;
        for (Eigen::Index j = 0; j < k; ++j) if (mask >> j & 1u) a.push_back(j);
        zc.setZero();
        if (!a.empty()) {
            const auto na = static_cast<Eigen::Index>(a.size());
            DenseMatrix Maa(na, na);
            Vector qa(na);
            for (Eigen::Index r = 0; r < na; ++r) {
                qa[r] = q[a[static_cast<std::size_t>(r)]];
                for (Eigen::Index c = 0; c < na; ++c)
                    Maa(r, c) = M(a[static_cast<std::size_t>(r)], a[static_cast<std::size_t>(c)]);
            }
            const Vector za = Maa.completeOrthogonalDecomposition().solve(-qa);
            if ((Maa * za + qa).cwiseAbs().maxCoeff() > tol * sc) continue;
            for (Eigen::Index r = 0; r < na; ++r) zc[a[static_cast<std::size_t>(r)]] = za[r];
        }
        wc = M * zc + q;
        if ((k && zc.minCoeff() < -tol * sc) || (k && wc.minCoeff() < -tol * sc)) continue;
        ++count;
        const int pop = static_cast<int>(a.size());
        if (pop < best_pop) { best_pop = pop; z = zc; w = wc; }
    }
    return count;
}

/// One diode port (D1): the conductance form has R_on = 1/g_on; a branch-form
/// diode its own R_on, 0 for the ideal diode (posed in OFF coordinates).
struct DiodePort {
    Real R_on;
    Real g_off;
    Real V_f;
    Real V_th;   // > V_f: hysteresis (D8); <= V_f: no meaning (D1)
};

/// The answer for one event (D11).
struct ModeSelection {
    std::vector<char> on;     // per port: 1 conducting after the event
    LcpStatus status = LcpStatus::Trivial;
    int pivots = 0;           // first LCP
    int pivots_total = 0;     // with tie re-solves and hysteresis re-solves
    int lcps = 0;             // LCPs solved for this event
    int ties = 0;             // still tied after widening: decided OFF
    int widenings = 0;        // re-solves at a widened step
    int released = 0;         // hysteresis ports released (D8)
    int shorted_held = 0;     // ideal ports shorted by a loop, gap zero within tol_w: held OFF
    int shorted_released = 0; // of those, released to the LCP (the others forward-bias them)
    int first_pass_ties = 0;  // ports tied at h_e (before widening)
    int leak_pins = 0;        // remaining ties ON because their current pins an island (D5)
    int pin_judgements = 0;   // events where the pins went to the judge (or its absence)
    int unfixed = 0;          // decided ports freed again in a widened pass (D5)
    int capped = 0;           // widenings shortened to the candidate mode's next event
    int enumerations = 0;     // non-passive: Lemke ended at a ray, the 2^k modes enumerated (D3)
    int nonunique_modes = 0;  // enumerations that found several modes (fewest flips taken)
    int recoordinated = 0;    // first passes re-posed in OFF coordinates after a failure (F-4-2)
    int rounding_ties = 0;    // gaps above tol_w inside the posed network's rounding: kept tied (F-Z-9)
    int gauge_released = 0;   // ON ports that only pinned a gauge island, released (F9, task 7.1)
    std::vector<char> tied;   // per port: left OFF as a remaining tie (not decided by any pass)
    std::vector<Real> tie_currents;   // |i| of each port tied at h_e (A)
};

/// Circuit scales for the absolute tolerances of D4.
struct CircuitScale {
    Real vscale = Real{1};    // volts (1 V floor)
    Real iscale = Real{1};    // amperes
    Real c_max = Real{0};     // largest capacitance (F): σ·C_max term of tol_i
};

class ModeSelector {
public:
    /// Tolerance coefficient of D4 (tol_w = tol·vscale).
    Real tol = Real{1e-9};
    /// Structural passivity of the circuit (D3). False: a secondary ray
    /// proves nothing, the modes are enumerated up to kMaxEnumerated ports.
    bool passive = true;
    /// F9's gauge release (task 7.1): 'lcp' only; the default's guard and
    /// 'shadow' decide as before.
    bool gauge_release = false;
    static constexpr Eigen::Index kMaxEnumerated = 12;
    /// Gaps inside the posed network's rounding stay ties (F-Z-9). False only to
    /// reproduce the pre-fix decision (a test hook).
    bool rounding_floor = true;

    /// The port LCP in the previous mode's coordinates: z_j = w_j for a
    /// port ON in the previous mode, i_j for one OFF; the complement
    /// ŵ = H·z + q is i_j (ON before) or w_j (OFF before). (Z, u): the
    /// k-port of the previous mode's companion network.
    static void hybrid_lcp(const DenseMatrix& Z, const Vector& u,
                           const std::vector<DiodePort>& ports,
                           const std::vector<char>& prev_on,
                           DenseMatrix& H, Vector& q) {
        HybridFactor f;
        f.build(Z, ports, prev_on, H);
        f.rhs(u, q);
    }

    /// The u-free part of hybrid_lcp: H, the factor of I + ZΓ, B and c,
    /// built from (Z, ports, prev_on) alone; rhs(u) is q.
    struct HybridFactor {
        Vector B, c;
        Eigen::PartialPivLU<DenseMatrix> F;
        void build(const DenseMatrix& Z, const std::vector<DiodePort>& ports,
                   const std::vector<char>& prev_on, DenseMatrix& H) {
            const Eigen::Index k = Z.rows();
            // e = Da·z + Γ·v (excess current over the previous stamp),
            // v = (I + ZΓ)⁻¹(u − Z·Da·z), ŵ = A·z + B·v + c
            Vector Da(k), Gm(k), A(k);
            B.resize(k);
            c.resize(k);
            for (Eigen::Index j = 0; j < k; ++j) {
                const auto& p = ports[static_cast<std::size_t>(j)];
                if (prev_on[static_cast<std::size_t>(j)]) {
                    Da[j] = Real{1} / p.R_on; Gm[j] = p.g_off;
                    A[j] = Real{1} / p.R_on; B[j] = Real{1} / p.R_on;
                    c[j] = -p.V_f / p.R_on;
                } else {
                    Da[j] = Real{1}; Gm[j] = Real{0};
                    A[j] = p.R_on; B[j] = Real{-1}; c[j] = p.V_f;
                }
            }
            DenseMatrix IZG = Z * Gm.asDiagonal();
            IZG.diagonal().array() += Real{1};
            F.compute(IZG);
            const DenseMatrix FZ = F.solve(Z);
            H = -(B.asDiagonal() * FZ * Da.asDiagonal());
            H.diagonal() += A;
        }
        void rhs(const Vector& u, Vector& q) const { q = B.asDiagonal() * F.solve(u) + c; }
    };

    /// Memo counters: hybrid factors / pivots built, and reused (bit-equal inputs).
    struct MemoStats { long hybrid_builds = 0, hybrid_reuses = 0, pivot_builds = 0,
                       pivot_reuses = 0, resistance_builds = 0, resistance_reuses = 0; };
    [[nodiscard]] const MemoStats& memo_stats() const noexcept { return memo_; }

    /// Select the mode after an event. `port_at(h, Z, u)` fills the
    /// k-port of the previous mode's BE companion network of step h
    /// (called at h_e, and at 100·h_e, 1e4·h_e on ties).
    ///
    /// Ties (D5, slice 2): a port with i ≤ tol_i and w ≤ tol_w at h_e is
    /// re-decided at the widened step with every port the h_e LCP did
    /// decide FIXED in its mode (principal pivot onto the decided basis,
    /// the LCP re-solved on the ties alone). Merging per-port answers of
    /// independent LCPs was not complementary: two diodes pinning one
    /// floating island swapped roles between h_e and 100·h_e and the
    /// merge kept both ON or neither. A tie remaining after 1e4·h_e is
    /// ON if its current pins an island (removing it would open its own
    /// gap beyond tol_w: i·R_jj > tol_w, R_jj its driving-point
    /// resistance — ~1/g_off for a leak-scale current holding a DC bus)
    /// and the mode with it OFF is not consistent, otherwise OFF (no
    /// current flows, both modes consistent).
    ///
    /// `judge(mode)` (optional; 1 consistent, 0 not, −1 unknown) is the
    /// engine's exact-trajectory check (D6 step 4). When given, it
    /// arbitrates the pins: the remaining ties go OFF if that mode is
    /// consistent, else the pinning ones are ON. The resistance test at
    /// the widest step alone also pins currents left by event location
    /// (pA at a series-pair turn-off, where the leak divider already
    /// centres the island and all-OFF is exact).
    ///
    /// `horizon(mode, decided)` (optional; +∞ when unknown) is the time to
    /// the first event of `mode` (ties OFF) on its exact trajectory, among
    /// the `decided` ports: a widened step never reaches past half of it.
    /// A decided port whose own current really reaches zero inside
    /// 1e4·h_e is a future event of that mode, not an undecided port:
    /// without the cap the widened pass read it as a contradiction,
    /// released it and turned the diode OFF that much early (a
    /// three-phase bank behind line inductors lost 11 µs of conduction,
    /// 0.13 V; DECISIONS #24).
    template <class PortFn, class JudgeFn = int (*)(const std::vector<char>&),
              class HorizonFn = Real (*)(const std::vector<char>&, const std::vector<char>&),
              class GaugeFn = bool (*)(const std::vector<char>&, std::size_t)>
    ModeSelection select(const std::vector<DiodePort>& ports,
                         const std::vector<char>& prev_on, PortFn&& port_at,
                         Real h_e, const CircuitScale& sc,
                         JudgeFn&& judge = [](const std::vector<char>&) { return -1; },
                         HorizonFn&& horizon = [](const std::vector<char>&, const std::vector<char>&) {
                             return std::numeric_limits<Real>::infinity();
                         },
                         GaugeFn&& releasable = [](const std::vector<char>&, std::size_t) {
                             return false;
                         }) {
        const auto k = static_cast<Eigen::Index>(ports.size());
        ModeSelection out;
        out.on.assign(ports.size(), 0);
        out.tied.assign(ports.size(), 0);
        if (k == 0) return out;
        st_.assign(ports.size(), 0);
        pin_.assign(ports.size(), 0);
        enum_ = nonunique_ = 0;
        const Real factors[3] = {Real{1}, Real{100}, Real{1e4}};
        Real h_prev = Real{0};
        // DECISIONS #30: a widened pass is posed in the candidate mode
        // (decided ports as decided, ties OFF) when the caller can pose
        // one; pivoting the previous mode's port matrix onto it read an
        // island's split through a block of condition ~R_island/R_on
        // (5e11: ±0.5 V on a 1e-11 V pair of turn-offs).
        constexpr bool kAnchored = std::is_invocable_v<PortFn&, Real, const std::vector<char>&,
                                                       DenseMatrix&, Vector&>;
        coords_of_(ports, prev_on, anchor_);
        prev_ = &prev_on;   // valid during this call only (read by solve_with_hysteresis_)
        for (int pass = 0; pass < 3; ++pass) {
            Real h = h_e * factors[pass];
            if (pass > 0) {
                bool tie = false;
                for (int s : st_) tie = tie || s < 0;
                if (!tie) break;
                mode_.resize(ports.size());
                decided_.resize(ports.size());
                for (std::size_t j = 0; j < ports.size(); ++j) {
                    mode_[j] = st_[j] > 0 ? 1 : 0;
                    decided_[j] = st_[j] >= 0 ? 1 : 0;
                }
                if constexpr (kAnchored) coords_of_(ports, mode_, anchor_);
                const Real cap = Real{0.5} * horizon(static_cast<const std::vector<char>&>(mode_),
                                                     static_cast<const std::vector<char>&>(decided_));
                if (cap < h) {
                    h = cap;
                    ++out.capped;
                } else {
                    // a tie held ON whose own current reaches zero inside the widened step is
                    // a short conduction, not an undecided port: widen to half its departure
                    // when that is still past the last pass (a boost diode's 54.5 ns turn-off
                    // read at 1e4·h_e = 55 ns was decided OFF; tasks.md, dsed lcp short conduction)
                    std::vector<char> on_mode(mode_.size()), all(mode_.size(), 1);
                    for (std::size_t j = 0; j < mode_.size(); ++j) on_mode[j] = st_[j] >= 0 ? mode_[j] : 1;
                    const Real cap_on = Real{0.5} * horizon(static_cast<const std::vector<char>&>(on_mode),
                                                            static_cast<const std::vector<char>&>(all));
                    if (cap_on > h_prev && cap_on < h) {
                        h = cap_on;
                        ++out.capped;
                    }
                }
                if (!(h > h_prev)) break;   // nothing further to see before that event
                ++out.widenings;
            }
            h_prev = h;
            if constexpr (kAnchored) port_at(h, static_cast<const std::vector<char>&>(anchor_), Z_, u_);
            else port_at(h, Z_, u_);
            hybrid_memo_(ports);
            H_he_ = H_;
            q_he_ = q_;
            gen_he_ = h_gen_;
            st_prev_ = st_;
            int piv = 0;
            LcpStatus status = LcpStatus::Trivial;
            // pass > 0: decided ports fixed. A fixed port whose complement
            // this LCP violates was not decided robustly (two diodes on one
            // high-impedance island split a tiny gap differently at each
            // step): it is freed and the pass solved again (bounded by k).
            for (Eigen::Index round = 0; round <= k; ++round) {
                coord_ = anchor_;
                fixed_.assign(ports.size(), 0);
                if (pass > 0) {
                    for (std::size_t j = 0; j < ports.size(); ++j) {
                        if (st_[j] < 0) continue;
                        fixed_[j] = 1;
                        coord_[j] = st_[j] > 0 ? 1 : 0;   // ON: z = w = 0; OFF: z = i = 0
                    }
                    H_ = H_he_;
                    q_ = q_he_;
                    h_gen_ = gen_he_;
                    if (!pivot_memo_(anchor_)) { status = LcpStatus::PivotCap; break; }
                }
                status = solve_with_hysteresis_(ports, sc, h, piv, out.released);
                out.shorted_held += shorted_held_;
                out.shorted_released += shorted_released_;
                out.rounding_ties += rounding_ties_;
                if (pass == 0 || (status != LcpStatus::Solution && status != LcpStatus::Trivial))
                    break;
                const Real tol_w = tol * sc.vscale;
                const Real tol_i = tol * sc.iscale + tol_w * sc.c_max / h;
                bool freed = false;
                for (Eigen::Index j = 0; j < k; ++j) {
                    auto& s = st_[static_cast<std::size_t>(j)];
                    if ((s == 0 && wg_[j] < -tol_w) || (s == 1 && i_[j] < -tol_i)) {
                        s = -1;
                        freed = true;
                        ++out.unfixed;
                    }
                }
                if (!freed) break;
            }
            // F-4-2: a port ON in the anchor is posed in hybrid coordinates, whose
            // row is 1/R_on − (1/R_on)²·Z: at R_on = 1e-6 behind a 1e9 Ω leak it
            // cancels to rounding (a negative diagonal, -1.3e-7 S) and Lemke ends on
            // a ray a passive circuit cannot have. Before a first-pass failure is
            // believed, the LCP is posed again with every port in OFF coordinates
            // (z = i, H = Z + R_on: no cancellation), the anchor the ideal ports use.
            if constexpr (kAnchored) {
                const bool any_on = std::any_of(anchor_.begin(), anchor_.end(),
                                                [](char c) { return c != 0; });
                if (pass == 0 && any_on &&
                    (status == LcpStatus::SecondaryRay || status == LcpStatus::PivotCap)) {
                    std::fill(anchor_.begin(), anchor_.end(), char{0});
                    port_at(h, static_cast<const std::vector<char>&>(anchor_), Z_, u_);
                    hybrid_memo_(ports);
                    H_he_ = H_;
                    q_he_ = q_;
                    gen_he_ = h_gen_;
                    coord_ = anchor_;
                    fixed_.assign(ports.size(), 0);
                    status = solve_with_hysteresis_(ports, sc, h, piv, out.released);
                    out.shorted_held += shorted_held_;
                    out.shorted_released += shorted_released_;
                    out.rounding_ties += rounding_ties_;
                    ++out.recoordinated;
                }
            }
            ++out.lcps;
            if (pass == 0) out.pivots = piv;
            out.pivots_total += piv;
            const bool failed = status == LcpStatus::SecondaryRay || status == LcpStatus::PivotCap
                                || status == LcpStatus::Unenumerable;
            if (pass == 0) out.status = status;
            if (failed && pass == 0) {
                out.enumerations = enum_;
                return out;
            }
            if (failed) { st_ = st_prev_; break; }  // a failed widening keeps the earlier decision
            const Real tol_w = tol * sc.vscale;
            for (Eigen::Index j = 0; j < k; ++j) {
                auto& s = st_[static_cast<std::size_t>(j)];
                if (pass == 0 && cls_[static_cast<std::size_t>(j)] < 0) {
                    ++out.first_pass_ties;
                    out.tie_currents.push_back(std::abs(i_[j]));
                }
                if (pass == 0 || s < 0) s = cls_[static_cast<std::size_t>(j)];
                if (s < 0)
                    pin_[static_cast<std::size_t>(j)] =
                        (i_[j] > Real{0} && i_[j] * port_resistance_(j) > tol_w) ? 1 : 0;
            }
        }
        out.enumerations = enum_;
        out.nonunique_modes = nonunique_;
        bool any_pin = false;
        for (Eigen::Index j = 0; j < k; ++j) {
            const auto ju = static_cast<std::size_t>(j);
            out.on[ju] = st_[ju] > 0 ? 1 : 0;      // remaining ties OFF
            any_pin = any_pin || (st_[ju] < 0 && pin_[ju]);
        }
        const bool pins_on = any_pin && judge(out.on) != 1;
        if (any_pin) ++out.pin_judgements;
        for (Eigen::Index j = 0; j < k; ++j) {
            const auto ju = static_cast<std::size_t>(j);
            if (st_[ju] >= 0) continue;
            if (pins_on && pin_[ju]) { out.on[ju] = 1; ++out.leak_pins; }
            else { ++out.ties; out.tied[ju] = 1; }
        }
        // F9 (task 7.1): a port ON only because it pins a gauge island is
        // released. `releasable(on, j)` (the caller's topology and judge): j's
        // release leaves its terminal on an island bounded by leaks alone, so
        // by KCL j carries their leak current only, and the mode without j is
        // consistent. Ports in order; each release is judged on the last mode.
        for (std::size_t j = 0; j < out.on.size(); ++j) {
            if (!gauge_release || !out.on[j] || !releasable(static_cast<const std::vector<char>&>(out.on), j))
                continue;
            out.on[j] = 0;
            ++out.gauge_released;
        }
        return out;
    }

    /// The mode a failed selection is classified on (F-4-1; one rule for every
    /// engine): `base` with every ideal port (R_on = 0) that the first pass's
    /// posed network does not reverse-bias (q_j, its gap at z = 0, below tol_w)
    /// closed. The engine's structure check on it names a loop of sources and
    /// closed ideal elements before the refusal says `consistent_mode`.
    [[nodiscard]] std::vector<char> closure_candidate(const std::vector<DiodePort>& ports,
                                                      std::vector<char> base, Real tol_w) const {
        for (std::size_t j = 0; j < ports.size() && j < static_cast<std::size_t>(q_he_.size()); ++j)
            if (ports[j].R_on == Real{0} && q_he_[static_cast<Eigen::Index>(j)] < tol_w) base[j] = 1;
        return base;
    }

    /// Physical port currents (A) and gaps (V) of the last LCP solved.
    [[nodiscard]] const Vector& last_current() const noexcept { return i_; }
    [[nodiscard]] const Vector& last_gap() const noexcept { return wg_; }

private:
    // The coordinates the port problem is posed in: the given mode, except
    // that an ideal port (R_on = 0, add-branch-form-ideal-switch 6.1) is
    // always in OFF coordinates (z = i, ŵ = w): ON, it is a constraint, not
    // a conductance, so hybrid_lcp's ON row (1/R_on) does not exist and the
    // caller cuts it out of the network (Z, u) instead. A port shorted by a
    // loop of sources and closed ideal elements then has Z_jj = 0: OFF when
    // the loop reverse-biases it (q_j > 0, the release of DECISIONS #12), no
    // solution when it forward-biases it. R_on > 0 ports keep their mode.
    static void coords_of_(const std::vector<DiodePort>& ports,
                           const std::vector<char>& mode, std::vector<char>& out) {
        out = mode;
        for (std::size_t j = 0; j < ports.size(); ++j)
            if (ports[j].R_on == Real{0}) out[j] = 0;
    }

    // ---- exact memos (add-branch-form-ideal-switch, 'lcp' cost) -------------
    // Each memo returns what its computation returns on bit-equal inputs, so a
    // hit gives the same bits as recomputing (the same code made the stored
    // values). H_ carries a generation h_gen_: equal generations, equal H_.

    template <class T>
    static bool same_bits_(const T& a, const T& b) {
        return a.size() == b.size() &&
               std::memcmp(a.data(), b.data(), static_cast<std::size_t>(a.size()) *
                                                   sizeof(typename T::Scalar)) == 0;
    }

    // hybrid_lcp on (Z_, u_, ports, anchor_) into (H_, q_): the factor is kept
    // while (Z_, ports, anchor_) repeat (a quiet stretch of one (mask, dt) and
    // mode), q while u_ repeats too (a widened pass on the site's own (Z, u)).
    void hybrid_memo_(const std::vector<DiodePort>& ports) {
        static_assert(sizeof(DiodePort) == 4 * sizeof(Real), "DiodePort is compared bitwise");
        const bool hit = hf_ready_ && same_bits_(Z_, hf_Z_) && anchor_ == hf_anchor_ &&
                         ports.size() == hf_ports_.size() &&
                         std::memcmp(ports.data(), hf_ports_.data(),
                                     ports.size() * sizeof(DiodePort)) == 0;
        if (!hit) {
            hf_.build(Z_, ports, anchor_, hf_H_);
            hf_Z_ = Z_;
            hf_anchor_ = anchor_;
            hf_ports_ = ports;
            hf_ready_ = true;
            hf_q_ok_ = false;
            hf_gen_ = ++gen_;
            ++memo_.hybrid_builds;
        } else {
            ++memo_.hybrid_reuses;
        }
        if (!(hf_q_ok_ && same_bits_(u_, hf_u_))) {
            hf_.rhs(u_, hf_q_);
            hf_u_ = u_;
            hf_q_ok_ = true;
        }
        H_ = hf_H_;
        q_ = hf_q_;
        h_gen_ = hf_gen_;
    }

    // pivot_to_coords_ with its matrix part kept per (h_gen_, coord_, prev_on):
    // on a hit H_ is the stored pivot and q_ is pivoted with the stored blocks
    // by the same expressions.
    struct PivotEntry {
        std::uint64_t gen_in = 0, gen_out = 0;
        std::vector<char> coord, prev;
        bool ok = false;
        DenseMatrix H, Bi, Hab;
        std::vector<Eigen::Index> idx, oth;
    };
    bool pivot_memo_(const std::vector<char>& prev_on) {
        for (auto& e : pivots_) {
            if (e.gen_in != h_gen_ || e.coord != coord_ || e.prev != prev_on) continue;
            ++memo_.pivot_reuses;
            if (!e.ok) return false;
            if (e.idx.empty()) return true;
            pivot_q_(e.Bi, e.Hab, e.idx, e.oth);
            H_ = e.H;
            h_gen_ = e.gen_out;
            return true;
        }
        ++memo_.pivot_builds;
        if (pivots_.size() >= kPivotMemo) pivots_.clear();
        PivotEntry& e = pivots_.emplace_back();
        e.gen_in = h_gen_;
        e.coord = coord_;
        e.prev = prev_on;
        e.ok = pivot_to_coords_(prev_on);
        if (e.ok && !idx_.empty()) {
            e.H = H_;
            e.Bi = pivot_Bi_;
            e.Hab = pivot_Hab_;
            e.idx = idx_;
            e.oth = oth_;
            e.gen_out = h_gen_ = ++gen_;
        }
        return e.ok;
    }
    static constexpr std::size_t kPivotMemo = 32;

    // q_ of the pivot onto idx (the blocks Bi = H_bb⁻¹, Hab of pivot_to_coords_).
    void pivot_q_(const DenseMatrix& Bi, const DenseMatrix& Hab,
                  const std::vector<Eigen::Index>& idx, const std::vector<Eigen::Index>& oth) {
        const auto nb = static_cast<Eigen::Index>(idx.size());
        const auto na = static_cast<Eigen::Index>(oth.size());
        Vector qb(nb), qa(na);
        for (Eigen::Index r = 0; r < nb; ++r) qb[r] = q_[idx[static_cast<std::size_t>(r)]];
        for (Eigen::Index r = 0; r < na; ++r) qa[r] = q_[oth[static_cast<std::size_t>(r)]];
        const Vector qbn = -(Bi * qb);
        const Vector qan = qa + Hab * qbn;
        for (Eigen::Index r = 0; r < nb; ++r) q_[idx[static_cast<std::size_t>(r)]] = qbn[r];
        for (Eigen::Index r = 0; r < na; ++r) q_[oth[static_cast<std::size_t>(r)]] = qan[r];
    }

    // Principal pivot of (H_, q_) from the previous mode's coordinates to
    // coord_ (z_j = w_j where coord_ is 1, i_j where 0). False when the
    // pivot block is singular.
    bool pivot_to_coords_(const std::vector<char>& prev_on) {
        const auto k = static_cast<Eigen::Index>(prev_on.size());
        idx_.clear();
        oth_.clear();
        for (Eigen::Index j = 0; j < k; ++j)
            (coord_[static_cast<std::size_t>(j)] != prev_on[static_cast<std::size_t>(j)] ? idx_ : oth_)
                .push_back(j);
        const auto nb = static_cast<Eigen::Index>(idx_.size());
        if (nb == 0) return true;
        const auto na = static_cast<Eigen::Index>(oth_.size());
        auto pick = [&](const std::vector<Eigen::Index>& r, const std::vector<Eigen::Index>& c) {
            DenseMatrix m(static_cast<Eigen::Index>(r.size()), static_cast<Eigen::Index>(c.size()));
            for (std::size_t i = 0; i < r.size(); ++i)
                for (std::size_t j = 0; j < c.size(); ++j)
                    m(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = H_(r[i], c[j]);
            return m;
        };
        const DenseMatrix Hbb = pick(idx_, idx_), Hba = pick(idx_, oth_);
        const DenseMatrix Hab = pick(oth_, idx_), Haa = pick(oth_, oth_);
        const Eigen::FullPivLU<DenseMatrix> lu(Hbb);
        if (!lu.isInvertible()) return false;
        const DenseMatrix Bi = lu.inverse();
        const DenseMatrix nBa = -(Bi * Hba);
        const DenseMatrix AB = Hab * Bi;
        const DenseMatrix Aa = Haa + Hab * nBa;
        pivot_q_(Bi, Hab, idx_, oth_);
        for (Eigen::Index r = 0; r < nb; ++r) {
            const Eigen::Index jr = idx_[static_cast<std::size_t>(r)];
            for (Eigen::Index c = 0; c < nb; ++c) H_(jr, idx_[static_cast<std::size_t>(c)]) = Bi(r, c);
            for (Eigen::Index c = 0; c < na; ++c) H_(jr, oth_[static_cast<std::size_t>(c)]) = nBa(r, c);
        }
        for (Eigen::Index r = 0; r < na; ++r) {
            const Eigen::Index jr = oth_[static_cast<std::size_t>(r)];
            for (Eigen::Index c = 0; c < nb; ++c) H_(jr, idx_[static_cast<std::size_t>(c)]) = AB(r, c);
            for (Eigen::Index c = 0; c < na; ++c) H_(jr, oth_[static_cast<std::size_t>(c)]) = Aa(r, c);
        }
        pivot_Bi_ = Bi;
        pivot_Hab_ = Hab;
        return true;
    }

    // Solve the LCP of (H_, q_) in the coordinates coord_, with fixed_
    // ports and OFF hysteresis ports held (z = 0), releasing each
    // hysteresis port whose voltage reaches V_th (D8, bounded: the held
    // set only shrinks), then classify every port into cls_.
    LcpStatus solve_with_hysteresis_(const std::vector<DiodePort>& ports,
                                     const CircuitScale& sc, Real h,
                                     int& pivots, int& released) {
        shorted_held_ = shorted_released_ = rounding_ties_ = 0;   // a failed solve adds none
        const auto k = static_cast<Eigen::Index>(ports.size());
        const Real tol_w0 = tol * sc.vscale;
        held_.assign(ports.size(), 0);
        short_.assign(ports.size(), 0);
        for (Eigen::Index j = 0; j < k; ++j) {
            const auto ju = static_cast<std::size_t>(j);
            const auto& p = ports[ju];
            // hysteresis holds a port that was OFF before the event (D8)
            held_[ju] = (fixed_[ju] || (!coord_[ju] && !(*prev_)[ju] && p.V_th > p.V_f)) ? 1 : 0;
            // An ideal port shorted by a loop (Z_jj = 0: its current scale
            // drops less than tol_w across it) whose gap is zero within
            // tol_w (V_f = 0 across a closed ideal switch): OFF, not decided
            // by the sign of the loop's round-off residual (a negative ulp
            // sent Lemke into its zero column, a ray).
            if (!held_[ju] && p.R_on == Real{0} && !coord_[ju] &&
                std::abs(H_(j, j)) * sc.iscale <= tol_w0 && q_[j] >= -tol_w0) {
                held_[ju] = short_[ju] = 1;
                ++shorted_held_;
            }
        }
        // impedance scale: currents are compared in volts (prototype)
        const Real zs = sc.vscale / sc.iscale;
        LcpStatus status = LcpStatus::Trivial;
        while (true) {
            free_.clear();
            for (Eigen::Index j = 0; j < k; ++j)
                if (!held_[static_cast<std::size_t>(j)]) free_.push_back(j);
            const auto nf = static_cast<Eigen::Index>(free_.size());
            Hs_.resize(nf, nf);
            qs_.resize(nf);
            for (Eigen::Index r = 0; r < nf; ++r) {
                const Eigen::Index jr = free_[static_cast<std::size_t>(r)];
                // ŵ of an ON-coordinate port is a current; z of an OFF one too
                const Real sr = coord_[static_cast<std::size_t>(jr)] ? zs : Real{1};
                qs_[r] = sr * q_[jr];
                for (Eigen::Index c = 0; c < nf; ++c) {
                    const Eigen::Index jc = free_[static_cast<std::size_t>(c)];
                    const Real scol = coord_[static_cast<std::size_t>(jc)] ? Real{1} : zs;
                    Hs_(r, c) = sr * H_(jr, jc) / scol;
                }
            }
            const LcpOutcome o = lemke_.solve(Hs_, qs_, zf_, wf_);
            pivots += o.pivots;
            status = o.status;
            if (status == LcpStatus::SecondaryRay && !passive) {
                // D3: on a non-passive problem a ray proves nothing; the
                // 2^k principal systems decide (fewest flips on several)
                if (nf > kMaxEnumerated) return LcpStatus::Unenumerable;
                ++enum_;
                const int n = enumerate_lcp(Hs_, qs_, zf_, wf_);
                if (n > 1) ++nonunique_;
                if (n > 0) status = LcpStatus::Solution;
            }
            if (status == LcpStatus::SecondaryRay || status == LcpStatus::PivotCap)
                return status;
            // back to physical coordinates; held ports: z = 0
            zfull_.setZero(k);
            for (Eigen::Index r = 0; r < nf; ++r) {
                const Eigen::Index j = free_[static_cast<std::size_t>(r)];
                zfull_[j] = coord_[static_cast<std::size_t>(j)] ? zf_[r] : zf_[r] / zs;
            }
            // held ports: their complement from the relation; free ports:
            // Lemke's own (exactly complementary) values
            what_ = H_ * zfull_ + q_;
            for (Eigen::Index r = 0; r < nf; ++r) {
                const Eigen::Index j = free_[static_cast<std::size_t>(r)];
                what_[j] = coord_[static_cast<std::size_t>(j)] ? wf_[r] / zs : wf_[r];
            }
            i_.resize(k);
            wg_.resize(k);
            for (Eigen::Index j = 0; j < k; ++j) {
                if (coord_[static_cast<std::size_t>(j)]) { wg_[j] = zfull_[j]; i_[j] = what_[j]; }
                else { i_[j] = zfull_[j]; wg_[j] = what_[j]; }
            }
            bool release = false;
            for (Eigen::Index j = 0; j < k; ++j) {
                const auto ju = static_cast<std::size_t>(j);
                const auto& p = ports[ju];
                // a shorted ideal port the others forward-bias: back to the LCP
                if (short_[ju] && held_[ju] && wg_[j] < -tol_w0) {
                    held_[ju] = short_[ju] = 0;
                    ++shorted_released_;
                    release = true;
                    continue;
                }
                if (short_[ju]) continue;
                // held OFF by hysteresis: i = 0, v = V_f − w
                if (held_[ju] && !fixed_[ju] && p.V_f - wg_[j] >= p.V_th) {
                    held_[ju] = 0;
                    ++released;
                    release = true;
                }
            }
            if (!release) break;
        }
        const Real tol_w = tol * sc.vscale;
        const Real tol_i = tol * sc.iscale + tol_w * sc.c_max / h;
        // A gap is only decided when it clears the rounding of the network it was
        // computed on: the port voltages (u) and the drops (Z·i) are ~1e10 V when a
        // widened pass is posed with an inductor's 13 A into g_off (the PSFB
        // rectifier's all-OFF anchor), and its 7.8e-7 V "gap" of one of two
        // symmetric diodes was that rounding, decided OFF (F-Z-9). Inside it the
        // port stays a tie for the next pass to decide. The floor exceeds tol_w only for
        // |u_j| + |Z_j|·|i| > tol_w / (16·k·eps) (2.8e7 V at k = 4, 400 V); below it nothing changes.
        const bool zk = Z_.rows() == k && Z_.cols() == k;
        const Real fl = Real{16} * static_cast<Real>(k) * std::numeric_limits<Real>::epsilon();
        const auto tol_w_dec = [&](Eigen::Index j) {   // port j's own row: |u_j| + Σ|Z_jc|·|i_c|
            if (!rounding_floor) return tol_w;
            Real net = j < u_.size() ? std::abs(u_[j]) : Real{0};
            if (zk)
                for (Eigen::Index c = 0; c < k; ++c) net += std::abs(Z_(j, c)) * std::abs(i_[c]);
            return std::max(tol_w, fl * net);
        };
        cls_.assign(ports.size(), 0);
        for (Eigen::Index j = 0; j < k; ++j) {
            const auto ju = static_cast<std::size_t>(j);
            int s;
            if (fixed_[ju]) s = coord_[ju] ? 1 : 0;
            else if (held_[ju] || wg_[j] > tol_w_dec(j)) s = 0;
            else if (wg_[j] > tol_w) { s = -1; ++rounding_ties_; }
            else if (i_[j] > tol_i) s = 1;
            else s = -1;
            cls_[ju] = s;
        }
        return status;
    }

    // Driving-point resistance dw_j/di_j of port j in the last solution's
    // mode (fixed ports in theirs, held ports OFF, a free port ON when it
    // carries current): the diagonal entry of the principal pivot of H_
    // onto the coordinates z_m = i_m (OFF and j), z_m = w_m (ON).
    [[nodiscard]] Real port_resistance_(Eigen::Index j) {
        const auto k = static_cast<Eigen::Index>(coord_.size());
        idx_.clear();   // ports whose coordinate leaves coord_
        for (Eigen::Index m = 0; m < k; ++m) {
            const auto mu = static_cast<std::size_t>(m);
            const bool on_now = m != j && (fixed_[mu] ? coord_[mu] != 0
                                                       : (!held_[mu] && i_[m] > Real{0}));
            if (on_now != (coord_[mu] != 0)) idx_.push_back(m);
        }
        const auto nb = static_cast<Eigen::Index>(idx_.size());
        if (nb == 0) return H_(j, j);
        const bool j_in = coord_[static_cast<std::size_t>(j)] != 0;   // j pivots too
        // the value is a function of (H_, idx_, j, j_in) alone: kept per generation
        for (const auto& e : resist_) {
            if (e.gen == h_gen_ && e.j == j && e.j_in == j_in && e.idx == idx_) {
                ++memo_.resistance_reuses;
                return e.r;
            }
        }
        ++memo_.resistance_builds;
        if (resist_.size() >= kResistMemo) resist_.clear();
        const Real r = port_resistance_solve_(j, j_in);
        resist_.push_back(ResistEntry{h_gen_, j, j_in, idx_, r});
        return r;
    }
    struct ResistEntry {
        std::uint64_t gen;
        Eigen::Index j;
        bool j_in;
        std::vector<Eigen::Index> idx;
        Real r;
    };
    static constexpr std::size_t kResistMemo = 64;

    [[nodiscard]] Real port_resistance_solve_(Eigen::Index j, bool j_in) {
        const auto nb = static_cast<Eigen::Index>(idx_.size());
        DenseMatrix Hbb(nb, nb);
        Vector hbj(nb), hjb(nb);
        Eigen::Index pj = -1;
        for (Eigen::Index r = 0; r < nb; ++r) {
            const Eigen::Index a = idx_[static_cast<std::size_t>(r)];
            if (a == j) pj = r;
            hbj[r] = H_(a, j);
            hjb[r] = H_(j, a);
            for (Eigen::Index c = 0; c < nb; ++c) Hbb(r, c) = H_(a, idx_[static_cast<std::size_t>(c)]);
        }
        const Eigen::FullPivLU<DenseMatrix> lu(Hbb);
        if (!lu.isInvertible()) return Real{0};       // undecidable: stays a tie
        if (j_in) return lu.inverse()(pj, pj);        // H'_jj = (H_ββ⁻¹)_jj
        return H_(j, j) - hjb.dot(lu.solve(hbj));     // Schur complement
    }

    LemkeSolver lemke_;
    MemoStats memo_;
    HybridFactor hf_;
    DenseMatrix hf_Z_, hf_H_, pivot_Bi_, pivot_Hab_;
    Vector hf_u_, hf_q_;
    std::vector<char> hf_anchor_, mode_, decided_;
    std::vector<DiodePort> hf_ports_;
    bool hf_ready_ = false, hf_q_ok_ = false;
    std::uint64_t gen_ = 0, h_gen_ = 0, hf_gen_ = 0, gen_he_ = 0;
    std::vector<PivotEntry> pivots_;
    std::vector<ResistEntry> resist_;
    DenseMatrix Z_, H_, Hs_, H_he_;
    Vector u_, q_, qs_, zf_, wf_, zfull_, what_, i_, wg_, q_he_;
    std::vector<int> st_, cls_, st_prev_;
    std::vector<char> held_, short_, coord_, fixed_, pin_, anchor_;
    const std::vector<char>* prev_ = nullptr;
    std::vector<Eigen::Index> free_, idx_, oth_;
    int enum_ = 0, nonunique_ = 0, shorted_held_ = 0, shorted_released_ = 0, rounding_ties_ = 0;
};

}  // namespace pulsim::events
