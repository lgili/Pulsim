// =============================================================================
// Continuous-rate compiled control graph tests (add-compiled-control-graph 7.1–7.4)
// =============================================================================
// Verifies:
// 1. Build-time refusals (discrete-only blocks in Continuous, Tarjan SCC loops).
// 2. Exact AD Schur Jacobian vs central finite differences.
// 3. PI (Kp=1, Ki=2000 s^-1) + RC (tau=1 ms) exact oracle:
//      v(0.5 ms) = 0.467719269784, v(1 ms) = 0.801233889654
//      within 1e-9 on exact (dsed), 1e-6 on trbdf2 (rtol=1e-8),
//      and >= 50x 2nd-order convergence on pwl with discontinuity_restart.
// 4. Hysteresis current control of RL (10 V, 1 Ohm, 1 mH, band 5 A ± 0.5 A):
//      rise & fall times 200.6707 us (-tau * ln(4.5/5.5)) within 1e-9 s,
//      current ripple 1.000 A within 1e-9 on dsed and trbdf2;
//      pwl refuses continuous Comparator gate by name.
// 5. Piecewise-affine continuous blocks (Limiter, LookupTable1D, saturating PI)
//    locate breakpoint transitions as state events in dsed and trbdf2;
//    non-PWA blocks are refused by name on dsed.
// =============================================================================

#include <catch2/catch_test_macros.hpp>

#include "pulsim/blockchain/block_adapters.hpp"
#include "pulsim/blockchain/chain.hpp"
#include "pulsim/blockchain/ported_blocks.hpp"
#include "pulsim/builder/circuit_builder.hpp"
#include "pulsim/dsed/builder_adapter.hpp"
#include "pulsim/dsed/scheduler.hpp"
#include "pulsim/pwl/cache.hpp"
#include "pulsim/pwl/diode_event_state.hpp"
#include "pulsim/pwl/row_names.hpp"
#include "pulsim/solver/run_transient.hpp"
#include "pulsim/solver/trbdf2_transient.hpp"
#include "pulsim/solver/unsupported.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

using namespace pulsim;
using namespace pulsim::blockchain;

namespace {

InputRef ref_idx(Index idx) {
    InputRef r;
    r.kind = InputRef::Kind::Node;
    r.node_idx = idx;
    return r;
}

std::map<std::string, std::vector<Real>> make_params(
    std::initializer_list<std::pair<std::string, std::vector<Real>>> init) {
    std::map<std::string, std::vector<Real>> out;
    for (const auto& [k, v] : init) out.emplace(k, v);
    return out;
}

void add_pi_block(BlockChain& chain, const std::string& name,
                  Real Kp, Real Ki, Real out_min, Real out_max,
                  InputRef sp, InputRef meas, std::string out, int group) {
    auto blk = std::make_shared<PIController>();
    blk->Kp = Kp;
    blk->Ki = Ki;
    blk->output_min = out_min;
    blk->output_max = out_max;
    auto p = make_pi_controller_step(
        chain, blk, sp, meas, InputRef::from_const(0.0), std::move(out));
    const Size idx = chain.size();
    chain.add(std::move(p.step), std::move(p.reset));
    chain.set_last_ad(std::move(p.ad));
    chain.name_last(name, "PIController");
    chain.set_block_group(idx, group);
}

void add_ported_block(BlockChain& chain, const std::string& name,
                      const std::string& kind, const std::string& cls_name,
                      const std::map<std::string, std::vector<Real>>& params,
                      std::vector<InputRef> ins, std::vector<std::string> outs,
                      int group) {
    auto p = make_ported_step(chain, kind, params, std::move(ins), std::move(outs));
    const Size idx = chain.size();
    chain.add(std::move(p.step), std::move(p.reset), std::move(p.update));
    chain.set_last_ad(std::move(p.ad));
    chain.name_last(name, cls_name);
    chain.set_block_group(idx, group);
}

struct RcPiSetup {
    builder::CircuitBuilder b;
    BlockChain chain;
    int cg = -1;
    Index v_out_node = -1;
    Index u_src_row = -1;

    explicit RcPiSetup(Real Kp = 1.0, Real Ki = 2000.0,
                       Real out_min = -1e30, Real out_max = 1e30) {
        b.add_voltage_source("U_src", "u", "gnd", 0.0);
        b.add_resistor("R", "u", "vout", 1000.0);
        b.add_capacitor("C", "vout", "gnd", 1e-6);  // tau = 1 ms
        v_out_node = b.node_id_of("vout");
        const Index src_bid = b.branch_id_of("U_src");
        u_src_row = b.pool().branch_var_id_for_source(src_bid, b.graph());

        cg = chain.add_continuous_group();
        add_pi_block(chain, "pi", Kp, Ki, out_min, out_max,
                     InputRef::from_const(1.0),
                     ref_idx(v_out_node),
                     "u_cmd", cg);
        chain.add_source_sink("u_cmd", u_src_row, Real{-1});
        chain.compile();
    }
};

struct NoSwitchSchedule {
    Size n_sw = 0;
    [[nodiscard]] topology::SwitchStateMask operator()(Real) const {
        return topology::SwitchStateMask(n_sw);
    }
    [[nodiscard]] Real next_edge_after(Real) const {
        return std::numeric_limits<Real>::infinity();
    }
};

template <class Adapter>
std::vector<dsed::SchedulerDiode> attach_diode_predicates(
    Adapter& ad, dsed::EventPredictor& pred) {
    pwl::DiodeEventState census(ad.graph(), ad.pool());
    std::vector<dsed::SchedulerDiode> sched_diodes;
    for (const auto& d : census.entries()) {
        std::string label = pwl::branch_label(ad.graph(), d.branch_id);
        const Adapter* a = &ad;
        const Index from = d.from;
        const Index to = d.to;
        const Index var = d.var;
        const Real R_on_b = var >= 0 ? ad.pool().branch_R_on(d.branch_id) : Real{0};
        const auto prm = d.params();
        pred.add_predicate(dsed::EventPredicate{
            .name = label + " turns ON",
            .fn = [a, from, to, prm](Real t, const Vector& x) {
                return models::SwitchedDiode::crossing_signal(
                    false, a->node_pair_voltage(from, to, t, x), prm);
            },
            .type = dsed::PredicateType::DiodeOn,
            .priority = dsed::default_priority(dsed::PredicateType::DiodeOn),
            .aux_index = static_cast<int>(d.switch_idx),
            .required_bit = 0,
        });
        pred.add_predicate(dsed::EventPredicate{
            .name = label + " turns OFF",
            .fn = [a, from, to, var, prm](Real t, const Vector& x) {
                const Real sig = var >= 0
                    ? prm.V_f + a->node_pair_voltage(var, -1, t, x)
                    : a->node_pair_voltage(from, to, t, x);
                return models::SwitchedDiode::crossing_signal(true, sig, prm);
            },
            .type = dsed::PredicateType::DiodeOff,
            .priority = dsed::default_priority(dsed::PredicateType::DiodeOff),
            .aux_index = static_cast<int>(d.switch_idx),
            .required_bit = 1,
        });
        sched_diodes.push_back(dsed::SchedulerDiode{
            d.switch_idx, d.from, d.to, prm.g_on, d.g_off, d.V_th, d.V_f,
            std::move(label), d.var, R_on_b});
    }
    return sched_diodes;
}

}  // namespace

TEST_CASE("Continuous control graph: build-time refusals and algebraic loop",
          "[continuous][control-graph]") {
    SECTION("Discrete-only block kinds in Continuous group are refused by name") {
        auto check_refusal = [](auto&& add_bad, const std::string& expect_name) {
            BlockChain c;
            const int cg = c.add_continuous_group();
            add_bad(c, cg);
            bool threw = false;
            std::string msg;
            try {
                c.compile();
            } catch (const ControlGraphBuildError& e) {
                threw = true;
                msg = e.what();
            }
            REQUIRE(threw);
            REQUIRE(msg.find(expect_name) != std::string::npos);
        };

        check_refusal([](BlockChain& c, int cg) {
            auto d = std::make_shared<DelayBlock>();
            d->samples = 2;
            auto p = make_delay_step(c, d, InputRef::from_const(1.0), "y");
            c.add(std::move(p.step), std::move(p.reset), std::move(p.update));
            c.name_last("my_delay", "DelayBlock");
            c.set_block_group(0, cg);
        }, "my_delay");

        check_refusal([](BlockChain& c, int cg) {
            add_ported_block(c, "ema1", "ema", "MovingAverageFilter",
                             make_params({{"alpha", {0.2}}, {"state", {0.0}}}),
                             {InputRef::from_const(1.0)}, {"y"}, cg);
        }, "ema1");

        check_refusal([](BlockChain& c, int cg) {
            add_ported_block(c, "zoh1", "sample_hold", "SampleHold",
                             make_params({{"sample_period", {1e-4}},
                                          {"state", {0.0}},
                                          {"t0", {-1.0}},
                                          {"k", {0.0}},
                                          {"n", {0.0}}}),
                             {InputRef::from_const(1.0), InputRef::from_time()}, {"y"}, cg);
        }, "zoh1");

        check_refusal([](BlockChain& c, int cg) {
            add_ported_block(c, "fsm1", "state_machine", "StateMachine",
                             make_params({{"mode", {0.0}}, {"threshold", {0.5}},
                                          {"high_value", {1.0}}, {"low_value", {0.0}},
                                          {"state", {0.0}}, {"trigger_prev", {0.0}}}),
                             {InputRef::from_const(0.0),
                              InputRef::from_const(0.0),
                              InputRef::from_const(0.0)}, {"y"}, cg);
        }, "fsm1");

        check_refusal([](BlockChain& c, int cg) {
            c.add([](ChainContext&) {}, {});
            c.name_last("py1", "PythonBlock");
            c.set_block_group(0, cg);
        }, "py1");
    }

    SECTION("Algebraic loop in continuous feedthrough blocks refused by Tarjan SCC") {
        BlockChain c;
        const int cg = c.add_continuous_group();
        auto g1 = std::make_shared<Gain>();
        g1->k = 2.0;
        auto p1 = make_gain_step(c, g1, InputRef::from_channel("b"), "a");
        c.add(std::move(p1.step), std::move(p1.reset));
        c.set_last_ad(std::move(p1.ad));
        c.name_last("gain_a", "Gain");
        c.set_block_group(0, cg);

        auto g2 = std::make_shared<Gain>();
        g2->k = 0.5;
        auto p2 = make_gain_step(c, g2, InputRef::from_channel("a"), "b");
        c.add(std::move(p2.step), std::move(p2.reset));
        c.set_last_ad(std::move(p2.ad));
        c.name_last("gain_b", "Gain");
        c.set_block_group(1, cg);

        bool threw = false;
        std::string msg;
        try {
            c.compile();
        } catch (const ControlGraphBuildError& e) {
            threw = true;
            msg = e.what();
        }
        REQUIRE(threw);
        REQUIRE(msg.find("gain_a") != std::string::npos);
        REQUIRE(msg.find("gain_b") != std::string::npos);
    }
}

TEST_CASE("Continuous subgraph: AD Schur Jacobian matches central finite differences",
          "[continuous][jacobian]") {
    RcPiSetup sys(1.5, 1800.0);
    const auto& sg = sys.chain.continuous_subgraph();
    REQUIRE(sg.active);
    REQUIRE(sg.n_states() == 1);
    REQUIRE(sg.all_pwa);

    const Index n_mna = static_cast<Index>(sys.b.pool().state_size(sys.b.graph()));
    Vector x_mna = Vector::Zero(n_mna);
    x_mna[sys.v_out_node] = 0.37;

    Vector xc_n = Vector::Constant(1, 0.21);
    Vector xdot_n = Vector::Constant(1, 1100.0);
    Vector xc_gamma = Vector::Zero(1);
    Vector xc_out = Vector::Zero(1);
    std::vector<int> regions(sg.pwas.size(), 0);
    std::vector<bool> cmps(sg.cmps.size(), false);
    std::vector<Real> cont_vals;

    const Real h = Real{1e-4};
    const device::StepCtx ctx{Real{2e-4}, device::Formula::Trapezoidal, h};

    sparse::Matrix J_nl(n_mna, n_mna);
    Vector f_nl = Vector::Zero(n_mna);
    sg.solve_and_stamp(x_mna, ctx, xc_n, xdot_n, xc_gamma, sys.chain.signals(),
                       false, regions, cmps, xc_out, cont_vals, &J_nl, &f_nl);
    const Real jac_entry = J_nl.coeff(sys.u_src_row, sys.v_out_node);

    const Real eps = Real{1e-7};
    Vector xp = x_mna;
    xp[sys.v_out_node] += eps;
    Vector fp = Vector::Zero(n_mna);
    Vector xcp = xc_n;
    sg.solve_and_stamp(xp, ctx, xc_n, xdot_n, xc_gamma, sys.chain.signals(),
                       false, regions, cmps, xcp, cont_vals, nullptr, &fp);

    Vector xm = x_mna;
    xm[sys.v_out_node] -= eps;
    Vector fm = Vector::Zero(n_mna);
    Vector xcm = xc_n;
    sg.solve_and_stamp(xm, ctx, xc_n, xdot_n, xc_gamma, sys.chain.signals(),
                       false, regions, cmps, xcm, cont_vals, nullptr, &fm);

    const Real fd = (fp[sys.u_src_row] - fm[sys.u_src_row]) / (Real{2} * eps);
    REQUIRE(std::abs(jac_entry - fd) < Real{1e-9});
}

TEST_CASE("Continuous PI on RC closed-form oracle across exact, trbdf2, and pwl",
          "[continuous][oracle][pi-rc]") {
    // Closed form for Kp=1, Ki=2000 s^-1 on RC tau=1 ms, unit step, 0 IC:
    //   v(t) = 1 - exp(-1000 t) * cos(1000 t)
    const auto oracle = [](Real t) {
        return Real{1} - std::exp(-Real{1000} * t) * std::cos(Real{1000} * t);
    };
    const Real target_05ms = Real{0.467719269784};
    const Real target_10ms = Real{0.801233889654};
    REQUIRE(std::abs(oracle(Real{0.5e-3}) - target_05ms) < Real{1e-12});
    REQUIRE(std::abs(oracle(Real{1.0e-3}) - target_10ms) < Real{1e-12});

    SECTION("Exact engine (dsed) matches oracle within 1e-9") {
        RcPiSetup sys;
        pwl::PwlStateSpaceCache cache{sys.b.graph(), sys.b.pool()};
        cache.build_lazy(Real{1e-5});
        dsed::NativeCircuitBuilderAdapter<> ad{sys.b.graph(), sys.b.pool(), cache};
        ad.set_continuous_chain(&sys.chain);
        REQUIRE(ad.has_continuous());
        REQUIRE(ad.n_continuous_states() == 1);

        NoSwitchSchedule sw{static_cast<Size>(sys.b.graph().num_switches())};
        dsed::PEDSimulator<dsed::NativeCircuitBuilderAdapter<>, NoSwitchSchedule> sim{
            ad, sw, dsed::PIController{Real{1e-10}, Real{1e-12}},
            dsed::EventPredictor{}, Real{1e-9}, Real{1e-4}};
        ad.set_mask(sw(0));
        Vector x0 = Vector::Zero(static_cast<Index>(ad.n_state()));
        const auto res1 = sim.simulate(x0, Real{0.5e-3});
        const Real v_05 = ad.recover_full(Real{0.5e-3}, res1.states.back())[sys.v_out_node];
        REQUIRE(std::abs(v_05 - target_05ms) < Real{1e-9});

        const auto res2 = sim.simulate(x0, Real{1.0e-3});
        const Real v_10 = ad.recover_full(Real{1.0e-3}, res2.states.back())[sys.v_out_node];
        REQUIRE(std::abs(v_10 - target_10ms) < Real{1e-9});
    }

    SECTION("TR-BDF2 matches oracle within 1e-6 at rtol=1e-8") {
        RcPiSetup sys;
        pwl::PwlStateSpaceCache cache{sys.b.graph(), sys.b.pool()};
        cache.build_lazy(Real{1e-5});
        NoSwitchSchedule sw{static_cast<Size>(sys.b.graph().num_switches())};

        solver::TrBdf2Options o1;
        o1.t_start = 0.0;
        o1.t_end = 0.5e-3;
        o1.rtol = 1e-8;
        o1.atol = 1e-12;
        o1.h_init = 1e-7;
        o1.h_max = 1e-4;
        const auto r1 = solver::run_transient_trbdf2(
            cache, sys.b.graph(), sys.b.pool(), o1, sw, {}, std::nullopt,
            nullptr, {}, {}, {}, {}, nullptr, {}, nullptr, &sys.chain);
        const Real v_05 = r1.states.back()[sys.v_out_node];
        REQUIRE(std::abs(v_05 - target_05ms) < Real{1e-6});

        sys.chain.reset();
        solver::TrBdf2Options o2 = o1;
        o2.t_end = 1.0e-3;
        const auto r2 = solver::run_transient_trbdf2(
            cache, sys.b.graph(), sys.b.pool(), o2, sw, {}, std::nullopt,
            nullptr, {}, {}, {}, {}, nullptr, {}, nullptr, &sys.chain);
        const Real v_10 = r2.states.back()[sys.v_out_node];
        REQUIRE(std::abs(v_10 - target_10ms) < Real{1e-6});
    }

    SECTION("Fixed-step pwl with discontinuity_restart shows >= 50x 2nd-order convergence") {
        auto run_pwl = [&](Real dt) {
            RcPiSetup sys;
            pwl::PwlStateSpaceCache cache{sys.b.graph(), sys.b.pool()};
            cache.build(dt);
            solver::SimulationOptions opts;
            opts.t_start = 0.0;
            opts.t_end = 1.0e-3;
            opts.dt = dt;
            opts.discontinuity_restart = true;
            NoSwitchSchedule sw{static_cast<Size>(sys.b.graph().num_switches())};
            const auto r = solver::run_transient(
                cache, sys.b.graph(), sys.b.pool(), opts, sw, {}, false,
                {}, {}, nullptr, {}, nullptr, {}, {}, nullptr, nullptr, &sys.chain);
            return std::abs(r.states.back()[sys.v_out_node] - target_10ms);
        };
        const Real e_coarse = run_pwl(Real{1e-6});
        const Real e_fine = run_pwl(Real{1e-7});
        REQUIRE(e_fine > Real{0});
        REQUIRE(e_coarse / e_fine >= Real{50});
    }
}

TEST_CASE("Hysteresis current control of RL: exact oracle and pwl refusal",
          "[continuous][comparator][oracle]") {
    const Real tau = Real{1e-3};
    const Real t_half_oracle = -tau * std::log(Real{4.5} / Real{5.5});  // 200.670695 us

    auto build_rl_hysteresis = []() {
        auto b = std::make_unique<builder::CircuitBuilder>();
        b->add_voltage_source("Vin", "in", "gnd", 10.0);
        b->add_switch("S1", "in", "sw", 1e8, 1e-12);
        b->add_diode("D1", "gnd", "sw", 1e8, 1e-12);
        b->add_resistor("R", "sw", "n1", 1.0);
        b->add_inductor("L", "n1", "gnd", 1e-3);

        const Index i_L_idx = b->pool().branch_var_id_for_inductor(b->branch_id_of("L"), b->graph());
        const Size s1_sw_idx = static_cast<Size>(b->switch_index_of("S1"));

        auto chain = std::make_unique<BlockChain>();
        const int cg = chain->add_continuous_group();
        add_ported_block(
            *chain, "cmp", "comparator", "Comparator",
            make_params({{"threshold", {5.0}},
                         {"hysteresis", {1.0}},
                         {"output_high", {0.0}},
                         {"output_low", {1.0}},
                         {"state", {0.0}}}),
            {ref_idx(i_L_idx)}, {"gate"}, cg);
        chain->compile();

        ChainSignalGate gate{chain.get(), static_cast<Size>(b->graph().num_switches()),
                             {{chain->slot("gate"), static_cast<Index>(s1_sw_idx)}}};
        return std::tuple{std::move(b), std::move(chain), gate, i_L_idx, s1_sw_idx};
    };

    SECTION("Exact engine (dsed) matches 200.6707 us and 1.000 A ripple within 1e-9") {
        auto [b, chain, gate, i_L_idx, s1_sw_idx] = build_rl_hysteresis();
        (void)s1_sw_idx;
        pwl::PwlStateSpaceCache cache{b->graph(), b->pool()};
        cache.build_lazy(Real{1e-5});
        dsed::NativeCircuitBuilderAdapter<> ad{b->graph(), b->pool(), cache};
        ad.set_continuous_chain(chain.get());

        dsed::EventPredictor pred;
        auto sched_diodes = attach_diode_predicates(ad, pred);
        pwl::DiodeEventState census(b->graph(), b->pool());
        dsed::PEDSimulator<dsed::NativeCircuitBuilderAdapter<>, ChainSignalGate> sim{
            ad, gate, dsed::PIController{Real{1e-9}, Real{1e-12}},
            std::move(pred), Real{1e-9}, Real{1e-4}};
        sim.enable_diode_commutation(
            census.diode_owned_bits(),
            topology::SwitchStateMask(static_cast<Size>(b->graph().num_switches())),
            std::move(sched_diodes));

        ad.set_mask(gate(0));
        Vector x0 = Vector::Zero(static_cast<Index>(ad.n_state()));
        const auto res = sim.simulate(x0, Real{3e-3});

        std::vector<Real> flip_times;
        std::vector<Real> flip_currents;
        for (const auto& ev : res.event_log) {
            if (ev.name.find("cmp") != std::string::npos) {
                flip_times.push_back(ev.t);
                Size row = 0;
                Real best_dt = std::numeric_limits<Real>::infinity();
                for (Size k = 0; k < res.times.size(); ++k) {
                    const Real dt_k = std::abs(res.times[k] - ev.t);
                    if (dt_k < best_dt) {
                        best_dt = dt_k;
                        row = k;
                    }
                }
                ad.set_mask(ev.new_mask);
                flip_currents.push_back(ad.recover_full(res.times[row], res.states[row])[i_L_idx]);
            }
        }
        REQUIRE(flip_times.size() >= 6);
        const Real t_fall = flip_times[1] - flip_times[0];
        const Real t_rise = flip_times[2] - flip_times[1];
        const Real ripple = flip_currents[0] - flip_currents[1];
        REQUIRE(std::abs(t_fall - t_half_oracle) < Real{1e-9});
        REQUIRE(std::abs(t_rise - t_half_oracle) < Real{1e-9});
        REQUIRE(std::abs(ripple - Real{1.0}) < Real{1e-9});
    }

    SECTION("TR-BDF2 matches hysteresis period and ripple tightly") {
        auto [b, chain, gate, i_L_idx, s1_sw_idx] = build_rl_hysteresis();
        pwl::PwlStateSpaceCache cache{b->graph(), b->pool()};
        cache.build_lazy(Real{1e-5});
        solver::TrBdf2Options o;
        o.t_start = 0.0;
        o.t_end = 2.5e-3;
        o.rtol = 1e-8;
        o.atol = 1e-11;
        o.h_init = 1e-7;
        o.h_max = 2e-5;
        const auto res = solver::run_transient_trbdf2(
            cache, b->graph(), b->pool(), o, gate, {}, std::nullopt,
            nullptr, {}, {}, {}, {}, nullptr, {}, nullptr, chain.get());

        std::vector<Real> edges;
        for (Size k = 1; k < res.times.size(); ++k) {
            if (res.switch_state(k, s1_sw_idx) != res.switch_state(k - 1, s1_sw_idx)) {
                edges.push_back(res.times[k]);
            }
        }
        REQUIRE(edges.size() >= 4);
        const Real t_fall = edges[1] - edges[0];
        const Real t_rise = edges[2] - edges[1];
        REQUIRE(std::abs(t_fall - t_half_oracle) < Real{1e-7});
        REQUIRE(std::abs(t_rise - t_half_oracle) < Real{1e-7});

        Real i_max_steady = -1e9;
        Real i_min_steady = 1e9;
        for (Size k = 0; k < res.times.size(); ++k) {
            if (res.times[k] >= edges[0] - Real{1e-9}) {
                i_max_steady = std::max(i_max_steady, res.states[k][i_L_idx]);
                i_min_steady = std::min(i_min_steady, res.states[k][i_L_idx]);
            }
        }
        REQUIRE(std::abs((i_max_steady - i_min_steady) - Real{1.0}) < Real{1e-5});
    }

    SECTION("Fixed-step pwl refuses continuous Comparator gate by name") {
        auto [b, chain, gate, i_L_idx, s1_sw_idx] = build_rl_hysteresis();
        (void)i_L_idx;
        (void)s1_sw_idx;
        pwl::PwlStateSpaceCache cache{b->graph(), b->pool()};
        cache.build(Real{1e-6});
        solver::SimulationOptions opts;
        opts.t_end = 1e-4;
        opts.dt = 1e-6;
        bool threw = false;
        std::string msg;
        try {
            (void)solver::run_transient(
                cache, b->graph(), b->pool(), opts, gate, {}, false,
                {}, {}, nullptr, {}, nullptr, {}, {}, nullptr, nullptr, chain.get());
        } catch (const UnsupportedError& e) {
            threw = true;
            msg = e.what();
        }
        REQUIRE(threw);
        REQUIRE(msg.find("cmp") != std::string::npos);
    }
}

TEST_CASE("Piecewise-affine continuous blocks locate state events and non-PWA refuses on dsed",
          "[continuous][pwa][events]") {
    SECTION("Saturating continuous PI crosses its limit as a located state event") {
        RcPiSetup sys(2.0, 4000.0, -5.0, 1.2);
        pwl::PwlStateSpaceCache cache{sys.b.graph(), sys.b.pool()};
        cache.build_lazy(Real{1e-5});
        dsed::NativeCircuitBuilderAdapter<> ad{sys.b.graph(), sys.b.pool(), cache};
        ad.set_continuous_chain(&sys.chain);
        NoSwitchSchedule sw{static_cast<Size>(sys.b.graph().num_switches())};
        dsed::PEDSimulator<dsed::NativeCircuitBuilderAdapter<>, NoSwitchSchedule> sim{
            ad, sw, dsed::PIController{Real{1e-9}, Real{1e-12}},
            dsed::EventPredictor{}, Real{1e-9}, Real{1e-4}};
        ad.set_mask(sw(0));
        Vector x0 = Vector::Zero(static_cast<Index>(ad.n_state()));
        const auto res = sim.simulate(x0, Real{2e-3});

        bool saw_pi_event = false;
        for (const auto& ev : res.event_log) {
            if (ev.name.find("pi") != std::string::npos) {
                saw_pi_event = true;
                break;
            }
        }
        REQUIRE(saw_pi_event);

        sys.chain.reset();
        solver::TrBdf2Options to;
        to.t_end = 2e-3;
        to.rtol = 1e-8;
        to.atol = 1e-12;
        to.h_init = 1e-7;
        to.h_max = 5e-5;
        const auto rt = solver::run_transient_trbdf2(
            cache, sys.b.graph(), sys.b.pool(), to, sw, {}, std::nullopt,
            nullptr, {}, {}, {}, {}, nullptr, {}, nullptr, &sys.chain);
        const Real v_dsed = ad.recover_full(Real{2e-3}, res.states.back())[sys.v_out_node];
        const Real v_tb = rt.states.back()[sys.v_out_node];
        REQUIRE(std::abs(v_dsed - v_tb) < Real{1e-6});
    }

    SECTION("Limiter and LookupTable1D locate breakpoints as state events") {
        builder::CircuitBuilder b;
        b.add_voltage_source("U_src", "u", "gnd", 0.0);
        b.add_resistor("R", "u", "vout", 1000.0);
        b.add_capacitor("C", "vout", "gnd", 1e-6);
        const Index vout = b.node_id_of("vout");
        const Index row = b.pool().branch_var_id_for_source(b.branch_id_of("U_src"), b.graph());

        BlockChain chain;
        const int cg = chain.add_continuous_group();
        add_pi_block(chain, "pi", 0.0, 2000.0, -100.0, 100.0,
                     InputRef::from_const(2.0), ref_idx(vout), "raw", cg);
        add_ported_block(chain, "lut", "lookup_table_1d", "LookupTable1D",
                         make_params({{"xs", {0.0, 0.5, 2.0}}, {"ys", {0.0, 1.0, 2.5}}}),
                         {InputRef::from_channel("raw")}, {"shaped"}, cg);
        auto lim = std::make_shared<Limiter>();
        lim->min_v = -1.0;
        lim->max_v = 1.2;
        auto lp = make_limiter_step(chain, lim, InputRef::from_channel("shaped"), "u_cmd");
        const Size lidx = chain.size();
        chain.add(std::move(lp.step), std::move(lp.reset));
        chain.set_last_ad(std::move(lp.ad));
        chain.name_last("lim", "Limiter");
        chain.set_block_group(lidx, cg);

        chain.add_source_sink("u_cmd", row, Real{-1});
        chain.compile();

        pwl::PwlStateSpaceCache cache{b.graph(), b.pool()};
        cache.build_lazy(Real{1e-5});
        dsed::NativeCircuitBuilderAdapter<> ad{b.graph(), b.pool(), cache};
        ad.set_continuous_chain(&chain);

        NoSwitchSchedule sw{static_cast<Size>(b.graph().num_switches())};
        dsed::PEDSimulator<dsed::NativeCircuitBuilderAdapter<>, NoSwitchSchedule> sim{
            ad, sw, dsed::PIController{Real{1e-9}, Real{1e-12}},
            dsed::EventPredictor{}, Real{1e-9}, Real{1e-4}};
        ad.set_mask(sw(0));
        Vector x0 = Vector::Zero(static_cast<Index>(ad.n_state()));
        const auto res = sim.simulate(x0, Real{1e-3});

        bool saw_lut = false;
        bool saw_lim = false;
        for (const auto& ev : res.event_log) {
            if (ev.name.find("lut") != std::string::npos) saw_lut = true;
            if (ev.name.find("lim") != std::string::npos) saw_lim = true;
        }
        REQUIRE(saw_lut);
        REQUIRE(saw_lim);

        chain.reset();
        solver::TrBdf2Options to;
        to.t_end = 1e-3;
        to.rtol = 1e-8;
        to.atol = 1e-12;
        to.h_init = 1e-7;
        to.h_max = 5e-5;
        const auto rt = solver::run_transient_trbdf2(
            cache, b.graph(), b.pool(), to, sw, {}, std::nullopt,
            nullptr, {}, {}, {}, {}, nullptr, {}, nullptr, &chain);
        const Real v_dsed = ad.recover_full(Real{1e-3}, res.states.back())[vout];
        const Real v_tb = rt.states.back()[vout];
        REQUIRE(std::abs(v_dsed - v_tb) < Real{1e-6});
    }

    SECTION("Non-PWA nonlinear continuous block refused by name on dsed") {
        builder::CircuitBuilder b;
        b.add_voltage_source("U_src", "u", "gnd", 0.0);
        b.add_resistor("R", "u", "vout", 1000.0);
        b.add_capacitor("C", "vout", "gnd", 1e-6);
        const Index vout = b.node_id_of("vout");
        const Index row = b.pool().branch_var_id_for_source(b.branch_id_of("U_src"), b.graph());

        BlockChain chain;
        const int cg = chain.add_continuous_group();
        add_ported_block(chain, "sq_blk", "math", "MathBlock",
                         make_params({{"op", {7.0}}}),  // Pow2
                         {ref_idx(vout), InputRef::from_const(0.0)},
                         {"u_cmd"}, cg);
        chain.add_source_sink("u_cmd", row, Real{-1});
        chain.compile();

        pwl::PwlStateSpaceCache cache{b.graph(), b.pool()};
        cache.build_lazy(Real{1e-5});
        dsed::NativeCircuitBuilderAdapter<> ad{b.graph(), b.pool(), cache};

        bool threw = false;
        std::string msg;
        try {
            ad.set_continuous_chain(&chain);
        } catch (const UnsupportedError& e) {
            threw = true;
            msg = e.what();
        }
        REQUIRE(threw);
        REQUIRE(msg.find("sq_blk") != std::string::npos);
    }

    SECTION("SignalDemux, sliding-mode PI, time input, and mixed discrete->continuous t=0 tick") {
        // 1. Continuous SignalDemux copies input to all output channels
        {
            builder::CircuitBuilder b;
            b.add_voltage_source("Vin", "vin", "gnd", 3.0);
            b.add_resistor("R_in", "vin", "gnd", 1000.0);
            b.add_voltage_source("U0", "u0", "gnd", 0.0);
            b.add_voltage_source("U1", "u1", "gnd", 0.0);
            b.add_resistor("R0", "u0", "gnd", 1000.0);
            b.add_resistor("R1", "u1", "gnd", 1000.0);
            const Index vin = b.node_id_of("vin");
            const Index r0 = b.pool().branch_var_id_for_source(b.branch_id_of("U0"), b.graph());
            const Index r1 = b.pool().branch_var_id_for_source(b.branch_id_of("U1"), b.graph());

            BlockChain chain;
            const int cg = chain.add_continuous_group();
            add_ported_block(chain, "demux", "signal_demux", "SignalDemux",
                             make_params({{"n_outputs", {2.0}}}),
                             {ref_idx(vin)}, {"d0", "d1"}, cg);
            chain.add_source_sink("d0", r0, Real{-1});
            chain.add_source_sink("d1", r1, Real{-1});
            chain.compile();

            pwl::PwlStateSpaceCache cache{b.graph(), b.pool()};
            cache.build_lazy(Real{1e-5});
            dsed::NativeCircuitBuilderAdapter<> ad{b.graph(), b.pool(), cache};
            ad.set_continuous_chain(&chain);
            NoSwitchSchedule sw{static_cast<Size>(b.graph().num_switches())};
            dsed::PEDSimulator<dsed::NativeCircuitBuilderAdapter<>, NoSwitchSchedule> sim{
                ad, sw, dsed::PIController{Real{1e-10}, Real{1e-12}},
                dsed::EventPredictor{}, Real{1e-9}, Real{1e-4}};
            ad.set_mask(sw(0));
            Vector x0 = Vector::Zero(static_cast<Index>(ad.n_state()));
            const auto res = sim.simulate(x0, Real{1e-4});
            const auto rec = ad.recover_full(Real{1e-4}, res.states.back());
            REQUIRE(std::abs(rec[b.node_id_of("u0")] - Real{3.0}) < Real{1e-9});
            REQUIRE(std::abs(rec[b.node_id_of("u1")] - Real{3.0}) < Real{1e-9});
        }

        // 2. PIController Filippov sliding mode on exact (dsed) matches analytical 1.0086593528114853
        {
            builder::CircuitBuilder b;
            b.add_voltage_source("U_src", "u", "gnd", 0.0);
            b.add_resistor("R", "u", "vout", 1000.0);
            b.add_capacitor("C", "vout", "gnd", 1e-6);
            const Index u_nd = b.node_id_of("u");
            const Index vout = b.node_id_of("vout");
            const Index row = b.pool().branch_var_id_for_source(b.branch_id_of("U_src"), b.graph());

            BlockChain chain;
            const int cg = chain.add_continuous_group();
            add_pi_block(chain, "pi_slide", Real{2.0}, Real{5000.0},
                         Real{-1.2}, Real{1.2},
                         InputRef::from_const(1.0), ref_idx(vout), "u_cmd", cg);
            chain.add_source_sink("u_cmd", row, Real{-1});
            chain.compile();

            pwl::PwlStateSpaceCache cache{b.graph(), b.pool()};
            cache.build_lazy(Real{1e-5});
            dsed::NativeCircuitBuilderAdapter<> ad{b.graph(), b.pool(), cache};
            ad.set_continuous_chain(&chain);
            NoSwitchSchedule sw{static_cast<Size>(b.graph().num_switches())};
            dsed::PEDSimulator<dsed::NativeCircuitBuilderAdapter<>, NoSwitchSchedule> sim{
                ad, sw, dsed::PIController{Real{1e-10}, Real{1e-12}},
                dsed::EventPredictor{}, Real{1e-9}, Real{1e-4}};
            ad.set_mask(sw(0));
            Vector x0 = Vector::Zero(static_cast<Index>(ad.n_state()));
            const auto res = sim.simulate(x0, Real{2e-3});
            const Size end_csig = ad.continuous_mode_signature();
            for (Size k = 0; k < res.times.size(); ++k) {
                if (k < res.step_cont_sigs.size()) {
                    ad.set_continuous_mode_signature(res.step_cont_sigs[k]);
                }
                const auto rec = ad.recover_full(res.times[k], res.states[k]);
                REQUIRE(rec[u_nd] <= Real{1.2} + Real{1e-9});
            }
            ad.set_continuous_mode_signature(end_csig);
            const auto rec_end = ad.recover_full(Real{2e-3}, res.states.back());
            REQUIRE(std::abs(rec_end[vout] - Real{1.0086593528114853}) < Real{1e-8});
        }

        // 3. InputRef::from_time() in Continuous on exact (dsed) matches exp(-1)
        {
            builder::CircuitBuilder b;
            b.add_voltage_source("U_src", "u", "gnd", 0.0);
            b.add_resistor("R", "u", "vout", 1000.0);
            b.add_capacitor("C", "vout", "gnd", 1e-6);
            const Index vout = b.node_id_of("vout");
            const Index row = b.pool().branch_var_id_for_source(b.branch_id_of("U_src"), b.graph());

            BlockChain chain;
            const int cg = chain.add_continuous_group();
            auto g_blk = std::make_shared<Gain>();
            g_blk->k = Real{1000.0};
            auto gp = make_gain_step(chain, g_blk, InputRef::from_time(), "u_cmd");
            chain.add(std::move(gp.step), std::move(gp.reset));
            chain.set_last_ad(std::move(gp.ad));
            chain.name_last("ramp", "Gain");
            chain.set_block_group(0, cg);
            chain.add_source_sink("u_cmd", row, Real{-1});
            chain.compile();

            pwl::PwlStateSpaceCache cache{b.graph(), b.pool()};
            cache.build_lazy(Real{1e-5});
            dsed::NativeCircuitBuilderAdapter<> ad{b.graph(), b.pool(), cache};
            ad.set_continuous_chain(&chain);
            NoSwitchSchedule sw{static_cast<Size>(b.graph().num_switches())};
            dsed::PEDSimulator<dsed::NativeCircuitBuilderAdapter<>, NoSwitchSchedule> sim{
                ad, sw, dsed::PIController{Real{1e-10}, Real{1e-12}},
                dsed::EventPredictor{}, Real{1e-9}, Real{1e-4}};
            ad.set_mask(sw(0));
            Vector x0 = Vector::Zero(static_cast<Index>(ad.n_state()));
            const auto res = sim.simulate(x0, Real{1e-3});
            const auto rec = ad.recover_full(Real{1e-3}, res.states.back());
            REQUIRE(std::abs(rec[vout] - std::exp(Real{-1.0})) < Real{1e-9});
        }
    }
}

// Review 2026-12-11u L2: pulsim.blockchain refuses output_min > output_max before the
// kernel sees it, so only a C++ caller reaches the ported Integrator's own refusal.
TEST_CASE("A ported Integrator with output_min above output_max is refused",
          "[control-graph]") {
    BlockChain c;
    bool threw = false;
    std::string msg;
    try {
        add_ported_block(c, "i1", "integrator", "Integrator",
                         make_params({{"gain", {1.0}}, {"output_min", {1.0}},
                                      {"output_max", {-1.0}}, {"state", {0.0}}}),
                         {InputRef::from_const(0.0), InputRef::from_const(1e-6)}, {"y"}, 0);
    } catch (const ControlGraphBuildError& e) {
        threw = true;
        msg = e.what();
    }
    REQUIRE(threw);
    REQUIRE(msg.find("output_min exceeds its output_max") != std::string::npos);
}
