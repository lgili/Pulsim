// =============================================================================
// Layer 2 V14 — IGBT Level 1 model tests
// =============================================================================
//
// Validates:
//   * Cutoff (V_GE < V_T): I_C ≈ 0.
//   * On-state linear conduction: I_C = (V_CE − V_CE_sat) / R_CE_sat.
//   * Gate sigmoid transition smooth + monotonic in V_GE.
//   * DevicePool round-trip + gate-node lookup.
//   * AD partials finite (3-terminal Jacobian).
//   * Newton integration: simple resistive load — IGBT
//     converges to the expected DC operating point.

#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>

#include "pulsim/builder/circuit_builder.hpp"
#include "pulsim/models/device_model.hpp"
#include "pulsim/models/igbt_level1.hpp"
#include "pulsim/pwl/cache.hpp"
#include "pulsim/pwl/device_pool.hpp"
#include "pulsim/pwl/nonlinear_refresh_mosfet_level1.hpp"
#include "pulsim/solver/run_transient.hpp"

#include <cmath>

using namespace pulsim;
using namespace pulsim::builder;
using namespace pulsim::models;
using namespace pulsim::pwl;
using namespace pulsim::topology;
using Catch::Approx;

namespace {

Real iC(const IgbtLevel1::Params& p, Real V_GE, Real V_CE) {
    const Real v[3] = {V_CE, 0.0, V_GE};   // c, e, g
    return IgbtLevel1::current<Real>(v, p);
}

}  // namespace

TEST_CASE("IgbtLevel1 — cutoff: I_C ≈ 0 when V_GE << V_T",
          "[v2][layer2_v14][igbt_level1][unit]") {
    IgbtLevel1::Params p{
        .V_CE_sat = 1.5, .R_CE_sat = 0.05,
        .V_T = 5.0, .kappa = 10.0};
    REQUIRE(std::abs(iC(p, 0.0, 10.0)) < 1e-3);
    REQUIRE(std::abs(iC(p, 3.0, 10.0)) < 1e-1);
}

TEST_CASE("IgbtLevel1 — on-state linear conduction matches analytical",
          "[v2][layer2_v14][igbt_level1][unit]") {
    IgbtLevel1::Params p{
        .V_CE_sat = 1.5, .R_CE_sat = 0.05,
        .V_T = 5.0, .kappa = 20.0};
    // V_GE=10, well above V_T=5 → α≈1.
    // V_CE=5 → I_C = (5 - 1.5)/0.05 = 70 A
    REQUIRE(iC(p, 10.0, 5.0) == Approx(70.0).margin(0.5));
    // V_CE=3 → I_C = (3 - 1.5)/0.05 = 30 A
    REQUIRE(iC(p, 10.0, 3.0) == Approx(30.0).margin(0.5));
}

TEST_CASE("IgbtLevel1 — Jacobian finite + physically correct",
          "[v2][layer2_v14][igbt_level1][unit]") {
    IgbtLevel1::Params p{
        .V_CE_sat = 1.5, .R_CE_sat = 0.05,
        .V_T = 5.0, .kappa = 10.0};
    ModelInputs<IgbtLevel1> v{5.0, 0.0, 10.0};  // c, e, g
    const auto [i, partials] =
        evaluate_current_and_jacobian<IgbtLevel1>(v, p);
    INFO("I_C = " << i
         << " ∂I/∂V_c = " << partials[0]
         << " ∂I/∂V_e = " << partials[1]
         << " ∂I/∂V_g = " << partials[2]);
    REQUIRE(std::isfinite(i));
    REQUIRE(std::isfinite(partials[0]));
    REQUIRE(std::isfinite(partials[1]));
    REQUIRE(std::isfinite(partials[2]));
    // Physical sanity:
    REQUIRE(partials[0] > 0);   // raising V_c → more I_C
    REQUIRE(partials[1] < 0);   // raising V_e → less I_C (V_CE and V_GE both drop)
    REQUIRE(partials[2] >= 0);  // raising V_g → α saturates above V_T (small dα/dV_g)
}

TEST_CASE("IgbtLevel1 — passive: I_C·V_CE >= 0, I_C(0) = 0, monotone in V_CE",
          "[v2][layer2_v14][igbt_level1][unit]") {
    // The unshifted smooth max sourced 3.3e-4 A at V_CE = 0 and up to
    // α·v_knee²/(4·R_CE_sat) = 0.5 mW for V_CE < 0 with the gate on.
    for (const Real vk : {0.01, 0.1}) {
        IgbtLevel1::Params p{.V_CE_sat = 1.5, .R_CE_sat = 0.05,
                             .V_T = 5.0, .kappa = 10.0, .v_knee = vk};
        for (const Real g : {-10.0, 0.0, 4.5, 5.0, 5.5, 15.0}) {
            REQUIRE(iC(p, g, 0.0) == 0.0);
            Real prev = -1e300;
            for (Real v = -20.0; v <= 20.0; v += 1e-3) {
                const Real i = iC(p, g, v);
                REQUIRE(i * v >= 0.0);
                REQUIRE(i >= prev);
                prev = i;
            }
            for (const Real v : {-1e3, -1e-9, 1e-9, 1e3}) REQUIRE(iC(p, g, v) * v >= 0.0);
        }
        // the shift is the constant α·s(−V_CE_sat)/R ≤ α·v_knee²/(4·V_CE_sat·R)
        const Real s_b = vk * vk / (2.0 * (std::sqrt(1.5 * 1.5 + vk * vk) + 1.5));
        const Real x = 5.0 - 1.5;
        const Real s_a = 0.5 * (x + std::sqrt(x * x + vk * vk));
        const Real a = 1.0 / (1.0 + std::exp(-10.0 * (15.0 - 5.0)));
        REQUIRE(iC(p, 15.0, 5.0) == Approx(a * (s_a - s_b) / 0.05).epsilon(1e-9));
        REQUIRE(s_b <= vk * vk / (4.0 * 1.5));
    }
    // V_CE_sat = 0 with v_knee² underflowing to 0: 0 at V_CE = 0, not 0/0
    IgbtLevel1::Params z{.V_CE_sat = 0.0, .R_CE_sat = 0.05, .V_T = 5.0,
                         .kappa = 10.0, .v_knee = 1e-170};
    REQUIRE(iC(z, 15.0, 0.0) == 0.0);
    REQUIRE(iC(z, 15.0, 1.0) == Approx(1.0 / 0.05));
    REQUIRE(iC(z, 15.0, -1.0) == 0.0);
}

TEST_CASE("IgbtLevel1 — AD Jacobian matches central differences",
          "[v2][layer2_v14][igbt_level1][unit]") {
    IgbtLevel1::Params p{.V_CE_sat = 1.5, .R_CE_sat = 0.05,
                         .V_T = 5.0, .kappa = 10.0};
    for (const Real g : {4.5, 5.0, 15.0}) {
        for (const Real vce : {-5.0, -0.3, 0.0, 0.5, 1.45, 1.5, 1.55, 3.0, 50.0}) {
            ModelInputs<IgbtLevel1> v{vce, 0.0, g};
            const auto [i, d] = evaluate_current_and_jacobian<IgbtLevel1>(v, p);
            for (int k = 0; k < 3; ++k) {
                const Real h = 1e-6 * std::max(Real{1}, std::abs(v[k]));
                auto vp = v, vm = v;
                vp[k] += h; vm[k] -= h;
                const Real fd = (IgbtLevel1::current<Real>(vp.data(), p)
                                 - IgbtLevel1::current<Real>(vm.data(), p)) / (2 * h);
                // central-difference rounding is ~2.2e-16·|i|/h: 1e-14 is 45x that
                REQUIRE(std::abs(fd - d[k]) <= 1e-6 * std::abs(d[k]) + 1e-14 * std::abs(i) / h + 1e-15);
            }
        }
    }
}

TEST_CASE("IgbtLevel1 — V_GE sweep: monotonic I_C",
          "[v2][layer2_v14][igbt_level1][unit]") {
    IgbtLevel1::Params p{
        .V_CE_sat = 1.5, .R_CE_sat = 0.05,
        .V_T = 5.0, .kappa = 10.0};
    Real prev = -1.0;
    for (Real V_GE = 0.0; V_GE <= 12.0; V_GE += 0.5) {
        const Real i = iC(p, V_GE, 5.0);
        if (V_GE > 5.5) REQUIRE(i >= prev);
        prev = i;
    }
}

TEST_CASE("DevicePool stores IgbtLevel1 params + gate node id",
          "[v2][layer2_v14][igbt_level1][unit]") {
    CircuitBuilder b;
    b.add_igbt_level1(
        "T1", "collector", "emitter", "gate",
        1.8, 0.04, 5.5, 12.0);
    REQUIRE(b.num_branches() == 1);
    REQUIRE(b.pool().kind_of(0) ==
            DevicePool::StoredKind::IgbtLevel1);
    REQUIRE(b.pool().igbt_level1_params(0).V_CE_sat ==
            Approx(1.8));
    REQUIRE(b.pool().igbt_level1_params(0).V_T == Approx(5.5));
    REQUIRE(b.pool().igbt_level1_gate_node(0) ==
            b.node_id_of("gate"));
}

// -----------------------------------------------------------------------------
// Newton integration: IGBT chopper-style circuit. V_in → R_in
// → collector → IGBT → emitter=gnd, with V_GE driven by a
// constant voltage source.
//
// At V_GE = 10 (V_OV = 5), expect IGBT in active region:
//   V_CE = V_CE_sat + R_CE_sat · I_C   (KVL via IGBT)
//   I_C = (V_in - V_CE) / R_in         (KVL via R_in)
//
// Self-consistent: V_in = V_CE + I_C · R_in
//                       = V_CE_sat + R_CE_sat·I_C + R_in·I_C
//                  I_C = (V_in - V_CE_sat) / (R_in + R_CE_sat)
//
// V_in=24, R_in=10, V_CE_sat=1.5, R_CE_sat=0.05:
//   I_C = (24 - 1.5) / 10.05 = 2.239 A
//   V_CE = 1.5 + 0.05 · 2.239 = 1.612 V
// -----------------------------------------------------------------------------

TEST_CASE("IgbtLevel1 — Newton solves chopper-style DC operating point",
          "[v2][layer2_v14][igbt_level1][integration]") {
    using namespace pulsim::solver;
    CircuitBuilder b;
    b.add_voltage_source("Vin", "vin", "gnd", 24.0);
    b.add_resistor("R_in", "vin", "collector", 10.0);
    b.add_voltage_source("VGE_src", "gate", "gnd", 10.0);
    b.add_igbt_level1(
        "T1", "collector", "gnd", "gate",
        1.5, 0.05, 5.0, 20.0);

    PwlStateSpaceCache cache(b.graph(), b.pool());
    cache.build();

    SimulationOptions opts{
        .t_start = 0.0, .t_end = 0.1, .dt = 0.01,
        .max_newton_iterations = 100};
    auto sw_fn = [](Real) {
        return SwitchStateMask(0);
    };
    auto refresh = make_combined_diode_mosfet_refresh();

    auto result = run_transient(
        cache, b.graph(), b.pool(),
        opts, sw_fn, {}, false, refresh);

    const Index c_idx = b.node_id_of("collector");
    REQUIRE(c_idx >= 0);
    const Real v_ce = result.states[
        result.num_steps() - 1][c_idx];
    INFO("V_CE = " << v_ce << " V (expected ~1.612)");
    REQUIRE(v_ce == Approx(1.612).margin(0.05));

    const Real i_c = (24.0 - v_ce) / 10.0;
    INFO("I_C = " << i_c << " A (expected ~2.239)");
    REQUIRE(i_c == Approx(2.239).margin(0.05));
}
