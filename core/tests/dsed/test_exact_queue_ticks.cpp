// add-unified-event-queue group 3 on the exact engine (PEDSimulator):
// control ticks from the run's event queue, monitors that never perturb,
// and the step hooks' commutation callback (the loss tracker's task 3.1).

#include <catch2/catch_test_macros.hpp>

#include "pulsim/builder/circuit_builder.hpp"
#include "pulsim/dsed/builder_adapter.hpp"
#include "pulsim/dsed/scheduler.hpp"
#include "pulsim/events/event_queue.hpp"
#include "pulsim/events/step_hooks.hpp"
#include "pulsim/models/switched_diode.hpp"
#include "pulsim/pwl/cache.hpp"
#include "pulsim/pwl/diode_event_state.hpp"
#include "pulsim/pwl/row_names.hpp"
#include "pulsim/record/recorder.hpp"
#include "pulsim/topology/switch_state.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

using namespace pulsim;
using namespace pulsim::dsed;

namespace {

// A PWM on one bit with declared edges; a tick writes `duty`.
struct Pwm {
    Size n;
    Index bit;
    Real T;
    Real* duty;
    [[nodiscard]] topology::SwitchStateMask operator()(Real t) const {
        topology::SwitchStateMask m(n);
        const Real u = t / T - std::floor(t / T);
        m.set(static_cast<Size>(bit), u < *duty);
        return m;
    }
    [[nodiscard]] Real next_edge_after(Real t) const {
        const Real k = std::floor(t / T);
        for (const Real c : {(k + *duty) * T, (k + 1) * T, (k + 1 + *duty) * T}) {
            if (c > t) return c;
        }
        return (k + 2) * T;
    }
};

struct Run {
    PEDResult<topology::SwitchStateMask> res;
    std::vector<events::TickInfo> ticks;
    std::vector<Real> tick_t;
    std::vector<std::uint64_t> counts;
    Size commutations = 0;
    std::vector<Real> commutation_t;
};

// Buck: 24 V, switch, PWL freewheel diode, 1 mH, 47 uF || 10 ohm.
Run run_buck(Real t_end, std::vector<events::Rate> rates, std::vector<bool> monitor,
             bool hooks_on, bool write_duty,
             const std::function<void(events::StepHooks&)>& more_hooks = {}) {
    builder::CircuitBuilder b;
    b.add_voltage_source("Vin", "in", "gnd", 24.0);
    b.add_switch("Q", "in", "sw", 1e2, 1e-9);
    b.add_diode("D", "gnd", "sw", 1e2, 1e-9);
    b.add_inductor("L", "sw", "out", 1e-3);
    b.add_capacitor("C", "out", "gnd", 47e-6);
    b.add_resistor("R", "out", "gnd", 10.0);
    pwl::PwlStateSpaceCache cache{b.graph(), b.pool()};
    using Adapter = NativeCircuitBuilderAdapter<>;
    Adapter ad{b.graph(), b.pool(), cache};
    EventPredictor pred;
    std::vector<SchedulerDiode> diodes;
    pwl::DiodeEventState census(ad.graph(), ad.pool());
    const topology::SwitchStateMask owned = census.diode_owned_bits();
    for (const auto& d : census.entries()) {
        std::string label = pwl::branch_label(ad.graph(), d.branch_id);
        const Adapter* a = &ad;
        const Index from = d.from;
        const Index to = d.to;
        const auto prm = d.params();
        for (const bool on : {false, true}) {
            const auto type = on ? PredicateType::DiodeOff : PredicateType::DiodeOn;
            pred.add_predicate(EventPredicate{
                .name = label + (on ? " turns OFF" : " turns ON"),
                .fn = [a, from, to, prm, on](Real t, const Vector& x) {
                    return models::SwitchedDiode::crossing_signal(
                        on, a->node_pair_voltage(from, to, t, x), prm);
                },
                .type = type,
                .priority = default_priority(type),
                .aux_index = static_cast<int>(d.switch_idx),
                .required_bit = on ? 1 : 0,
            });
        }
        diodes.push_back(SchedulerDiode{d.switch_idx, d.from, d.to, d.g_on, d.g_off,
                                        d.V_th, d.V_f, std::move(label)});
    }
    const auto n_sw = static_cast<Size>(ad.graph().num_switches());
    Real duty = 0.5;
    Pwm pwm{n_sw, b.switch_index_of("Q"), 1e-5, &duty};
    PEDSimulator<Adapter, Pwm> sim(ad, pwm, PIController{1e-6, 1e-9}, std::move(pred),
                                   Real{1e-9}, Real{1e-5}, 1);
    sim.enable_diode_commutation(owned, topology::SwitchStateMask(n_sw), std::move(diodes));
    sim.set_event_projection(true);
    Run out;
    events::StepHooks hooks;
    if (hooks_on) {
        hooks.on_commutation([&](const events::Commutation& c) {
            out.commutation_t.push_back(c.t);
        });
        sim.set_hooks(&hooks);
    }
    if (more_hooks) {
        more_hooks(hooks);
        sim.set_hooks(&hooks);
    }
    if (!rates.empty()) {
        events::TickPlan plan;
        plan.rates = std::move(rates);
        plan.monitor = std::move(monitor);
        plan.fn = [&](std::uint32_t j, const events::TickInfo& info, Real t, const Vector&) {
            if (j == 0) {
                out.ticks.push_back(info);
                out.tick_t.push_back(t);
            }
            if (write_duty && j == 0) duty = info.k % 2 == 0 ? 0.3 : 0.6;
        };
        sim.set_ticks(std::move(plan));
    }
    ad.set_mask(pwm(0.0));
    out.res = sim.simulate(Vector::Zero(ad.n_state()), t_end);
    out.counts = sim.tick_counts();
    out.commutations = hooks.commutations();
    return out;
}

bool same_bytes(const std::vector<Real>& a, const std::vector<Real>& b) {
    return a.size() == b.size()
        && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(Real)) == 0);
}

bool same_states(const solver::StateTrajectory& a, const solver::StateTrajectory& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i].size() != b[i].size()
            || std::memcmp(a[i].data(), b[i].data(), sizeof(Real) * a[i].size()) != 0) {
            return false;
        }
    }
    return true;
}

}  // namespace

TEST_CASE("Exact engine: control ticks come from the queue at k*T, ceil(span/T) of them",
          "[v2][dsed][event_queue]") {
    const Real T = 1e-4 / 3.0;
    const Run r = run_buck(1e-3, {events::Rate{T}}, {}, false, true);
    REQUIRE(r.ticks.size() == 30);                  // ceil(1e-3 / T)
    REQUIRE(r.counts == std::vector<std::uint64_t>{30});
    for (std::size_t k = 0; k < r.ticks.size(); ++k) {
        CHECK(r.ticks[k].k == k);
        // integer tick arithmetic: (0 + 0) + k*T, exactly
        CHECK(r.ticks[k].scheduled_t == Real{0} + static_cast<Real>(k) * T);
        // the step lands on it to the engine's time tolerance
        CHECK(std::abs(r.tick_t[k] - r.ticks[k].scheduled_t) <= 1e-12);
    }
}

TEST_CASE("Exact engine: a monitor changes nothing the run computes",
          "[v2][dsed][event_queue]") {
    const Run ref = run_buck(1e-3, {}, {}, false, false);
    const Run mon = run_buck(1e-3, {events::Rate{1e-4 / 3.0}}, {true}, false, false);
    REQUIRE(mon.counts == std::vector<std::uint64_t>{30});
    CHECK(same_bytes(mon.res.times, ref.res.times));
    CHECK(same_states(mon.res.states, ref.res.states));
    // control: the same rate as a controller lands its ticks
    const Run ctl = run_buck(1e-3, {events::Rate{1e-4 / 3.0}}, {false}, false, false);
    CHECK_FALSE(same_bytes(ctl.res.times, ref.res.times));
}

TEST_CASE("Exact engine: on_commutation fires at every change of the integrated mask",
          "[v2][dsed][event_queue]") {
    const Run r = run_buck(1e-3, {events::Rate{1e-5}}, {}, true, true);
    // the result's own record: the mask each recorded step was integrated under
    const auto& m = r.res.step_masks;
    REQUIRE(m.size() == r.res.times.size());
    Size changes = 0;
    std::vector<Real> t_changes;
    for (std::size_t i = 1; i < m.size(); ++i) {
        if (!(m[i] == m[i - 1])) {
            ++changes;
            t_changes.push_back(r.res.times[i - 1]);
        }
    }
    REQUIRE(changes > 100);           // gate edges and diode turn-offs over 100 periods
    CHECK(r.commutations == changes);
    CHECK(r.commutation_t == t_changes);
}

TEST_CASE("exact engine: a recorder fed in-loop through set_hooks equals the stored-array pass",
          "[dsed][record]") {
    // add-probes-and-recorders: the scheduler's accepted-step hook carries
    // the LEFT limit at an event sample (the stored row there is the right
    // limit; pre_event_states holds the left one), so the in-loop record
    // is the left-limit table: same samples, same arithmetic.
    record::RecorderSpec spec;
    spec.windows = {{0.2e-3 + 1.3e-9, 0.9e-3 - 2.1e-9}};
    spec.period = 1e-5;
    spec.offset = 0.5e-3;
    auto make = [&] {
        std::vector<record::Probe> ps{record::Probe::compile("v(x0)"),
                                      record::Probe::compile("v(x1)*v(x1)")};
        record::Recorder r(std::move(ps), spec);
        const std::vector<std::string> names{"v(x0)", "v(x1)"};
        r.bind(names);
        return r;
    };
    auto live = make();
    const Run run = run_buck(1e-3, {}, {}, false, false, [&](events::StepHooks& h) {
        record::attach(h, live, {0, 1});
    });
    const auto& res = run.res;
    REQUIRE(res.times.size() > 100);
    REQUIRE(!res.pre_event_index.empty());   // the diode and the switch commute
    // the hook starts at the end of the first step: feed from row 1
    std::vector<Real> t(res.times.begin() + 1, res.times.end()), x;
    std::vector<Vector> rows(res.states.begin() + 1, res.states.end());
    for (std::size_t j = 0; j < res.pre_event_index.size(); ++j) {
        if (res.pre_event_index[j] >= 1) rows[res.pre_event_index[j] - 1] = res.pre_event_states[j];
    }
    for (const auto& r : rows) x.insert(x.end(), {r[0], r[1]});
    auto stored = make();
    record::feed_table(stored, t, x, 2, {}, {});
    REQUIRE(live.n_samples() == stored.n_samples());
    for (std::size_t k = 0; k < live.windows().size(); ++k) {
        const auto& a = live.windows()[k];
        const auto& b = stored.windows()[k];
        CHECK(a.complete());
        CHECK(std::abs(a.integral - b.integral) <= 1e-12 * std::abs(b.integral) + 1e-300);
        CHECK(std::abs(a.sq3 - b.sq3) <= 1e-12 * std::abs(b.sq3) + 1e-300);
    }
    // period storage is pre-sized by feed_table's reserve and grown lazily
    // in-loop: compare the windows both hold (the trailing ones are empty)
    const std::size_t np = std::min(live.periods().size(), stored.periods().size());
    REQUIRE(np >= 2 * 40);
    for (std::size_t k = 0; k < np; ++k) {
        CHECK(live.periods()[k].complete() == stored.periods()[k].complete());
        CHECK(std::abs(live.periods()[k].integral - stored.periods()[k].integral)
              <= 1e-12 * std::abs(stored.periods()[k].integral) + 1e-300);
    }
}

// The passive-mode energy guard (second line of defence behind the reduction's refinement):
// the numbers of the ideal LLC's "only D3 ON" mode before the cure, in small. State 0 is a
// 100 uF capacitor whose row read +116 S for -0.2 S, state 1 an inductor it feeds.
TEST_CASE("dsed: a passive mode whose reduced A creates energy is named",
          "[dsed][passive_mode_guard]") {
    using Adapter = NativeCircuitBuilderAdapter<>;
    Adapter::LTIEntry e;
    e.state_is_cap = {true, false};
    e.state_mass = {1e-4, 1e-3};
    e.state_labels = {"Cout", "Lr"};
    e.A = DenseMatrix::Zero(2, 2);
    e.A << -2000.0, 1e4, -1e3, -50.0;   // healthy: -0.2 S on C, the LC coupling skew in energy
    CHECK(Adapter::passive_mode_violation(e, 3e-4).first.empty());
    e.A(0, 0) = 1.16215e6;              // +116.2 S on the capacitor's row
    const auto bad = Adapter::passive_mode_violation(e, 3e-4);
    CHECK(bad.first == "Cout");
    CHECK(bad.second.find("grows at") != std::string::npos);
    // a rate that cannot show over the run (growth below 1e-6) is round-off, not refused
    e.A(0, 0) = 1e-3;
    CHECK(Adapter::passive_mode_violation(e, 3e-4).first.empty());
    // a state inside a constraint is not judged alone (its unit vector is off the manifold)
    e.A(0, 0) = 1.16215e6;
    e.constraint_K = DenseMatrix::Zero(1, 2);
    e.constraint_K << 1.0, 0.0;
    CHECK(Adapter::passive_mode_violation(e, 3e-4).first.empty());
    // the eigenvector reading: no diagonal is positive, the mode still gains energy
    e.constraint_K.resize(0, 2);
    e.state_mass = {1.0, 1.0};
    e.state_is_cap = {true, true};
    e.A << -1.0, 3.0, 3.0, -1.0;        // symmetric in energy: eigenvalues +2, -4
    CHECK(Adapter::passive_mode_violation(e, 1.0).first.empty());   // no eigenbasis: not read
    e.exact = make_exact_lti(e.A, Vector::Zero(2));
    const auto mode = Adapter::passive_mode_violation(e, 1.0);
    CHECK_FALSE(mode.first.empty());
    CHECK(mode.second.find("gains energy") != std::string::npos);
}

// The locator's pre-test (above_ceiling) must never sit under the bound it replaces: the
// ceiling of a node pair's rounding scale holds for every state inside |x|inf and every
// time, in every mode of a rectifier fed by a sine source.
TEST_CASE("dsed: the node-pair scale ceiling bounds the scale it stands for",
          "[dsed][scale_ceiling]") {
    builder::CircuitBuilder b;
    b.add_sine_voltage_source("V", "a", "gnd", 0.0, 325.0, 50.0);
    b.add_diode("D1", "a", "p", 1e3, 1e-9);
    b.add_diode("D2", "gnd", "a", 1e3, 1e-9);
    b.add_inductor("L", "p", "o", 1e-3);
    b.add_capacitor("C", "o", "gnd", 1e-3);
    b.add_resistor("R", "o", "gnd", 1e5);
    pwl::PwlStateSpaceCache cache{b.graph(), b.pool()};
    NativeCircuitBuilderAdapter<> ad{b.graph(), b.pool(), cache};
    pwl::DiodeEventState census(ad.graph(), ad.pool());
    for (int bits = 0; bits < 4; ++bits) {
        topology::SwitchStateMask m(2);
        m.set(0, (bits & 1) != 0);
        m.set(1, (bits & 2) != 0);
        ad.set_mask(m);
        const Index n = ad.n_state();
        for (int k = 0; k < 7; ++k) {
            const Real t = 1.7e-3 * static_cast<Real>(k);
            Vector x(n);
            for (Index i = 0; i < n; ++i)   // signs and sizes vary with (i, k)
                x[i] = (((i + k) % 2) != 0 ? -1.0 : 1.0) * 300.0 / static_cast<Real>(1 + (i * 3 + k) % 5);
            const Real xinf = x.cwiseAbs().maxCoeff(), binf = ad.source_abs_max(t);
            for (const auto& d : census.entries()) {
                const auto [S, F] = ad.node_pair_scale_ceiling(d.from, d.to, xinf, binf);
                const Real s = ad.node_pair_voltage_scale(d.from, d.to, t, x);
                CHECK(S >= s * (1.0 - 1e-12));
                CHECK(std::abs(ad.node_pair_voltage(d.from, d.to, t, x)) <= S * (1.0 + 1e-12));
                CHECK(F == ad.node_pair_voltage_forced(d.from, d.to));
            }
        }
    }
}
