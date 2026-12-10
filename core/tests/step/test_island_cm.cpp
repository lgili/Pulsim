// IslandCommonMode on the fixed engine's cut rows (pinned): the shift of an island with
// winding-only nodes (fix/pwl-island-weights). A row that lost an island's common mode by δ
// moves its core nodes by δ and each winding-only node by its own KCL's share w·δ; apply must
// take exactly that back. x0 = 0 (every KCL met, the island's sum 0) plus that loss.

#include <catch2/catch_test_macros.hpp>

#include "pulsim/builder/circuit_builder.hpp"
#include "pulsim/pwl/diode_event_state.hpp"
#include "pulsim/pwl/history_state.hpp"
#include "pulsim/solver/step/island_cm.hpp"
#include "pulsim/topology/switch_state.hpp"

#include <cmath>
#include <memory>
#include <string>
#include <vector>

using namespace pulsim;

namespace {

struct Row {
    builder::CircuitBuilder b;
    Vector x;
    step::IslandCommonMode cm;
    std::unique_ptr<pwl::DiodeEventState> d;   // apply reads it live
    bool on = false;
    void setup() {
        pwl::HistoryState h(b.graph(), b.pool());
        d = std::make_unique<pwl::DiodeEventState>(b.graph(), b.pool());
        on = cm.setup(b.graph(), b.pool(), h, *d, nullptr, nullptr, true, true);
        x = Vector::Zero(static_cast<Index>(b.pool().state_size(b.graph())));
    }
    Real& v(const char* n) { return x[b.node_id_of(n)]; }
    Index sn(const char* n) { return cm.sn[static_cast<Size>(b.node_id_of(n))]; }
};

void core(builder::CircuitBuilder& b, const std::string& s, bool tie) {
    b.add_capacitor("Ci" + s, "p" + s, "n" + s, 2e-3);
    if (tie) {
        b.add_resistor("Rp" + s, "p" + s, "gnd", 1e6);
        b.add_resistor("Rn" + s, "n" + s, "gnd", 1e6);
    }
}

}  // namespace

TEST_CASE("island_cm: winding-only nodes joined to each other keep their KCL", "[island_cm]") {
    // chain: q (L1 from p) and r (L2 from n) joined by 1 kOhm, each tied to ground: their
    // KCLs give w_q = w_r = 0 (the earlier per-node weight gave 0.999 and moved them)
    Row c;
    core(c.b, "", true);
    c.b.add_inductor("L1", "p", "q", 1.0);
    c.b.add_inductor("L2", "n", "r", 1.0);
    c.b.add_resistor("Rqr", "q", "r", 1e3);
    c.b.add_resistor("Rg", "q", "gnd", 1e6);
    c.b.add_resistor("Rr", "r", "gnd", 1e6);
    c.setup();
    REQUIRE(c.on);
    c.v("p") = c.v("n") = 0.25;
    c.cm.apply(c.x, c.b.pool());
    CHECK(std::abs(c.v("p")) <= 1e-12);
    CHECK(std::abs(c.v("n")) <= 1e-12);
    CHECK(c.v("q") == 0.0);
    CHECK(c.v("r") == 0.0);
}

TEST_CASE("island_cm: a winding-only node between two others follows its KCL", "[island_cm]") {
    // p -L1- m -1 kOhm- q -L2- n with a tie on q: w_m = w_q = 0; then with a 1 kOhm m -> p
    // as well, w_m = (1e-3 + 1e-3·w_q) / 2e-3 and w_q = 1e-3·w_m / (1e-3 + 1e-6)
    for (const bool mp : {false, true}) {
        Row c;
        core(c.b, "", true);
        c.b.add_inductor("L1", "p", "m", 1.0);
        c.b.add_resistor("Rmq", "m", "q", 1e3);
        c.b.add_inductor("L2", "q", "n", 1.0);
        c.b.add_resistor("Rg", "q", "gnd", 1e6);
        if (mp) c.b.add_resistor("Rmp", "m", "p", 1e3);
        c.setup();
        REQUIRE(c.on);
        const Real d = 0.5, gq = 1e-3 / (1e-3 + 1e-6);
        const Real wm = mp ? 1 / (2 - gq) : 0, wq = gq * wm;
        c.v("p") = c.v("n") = d;
        c.v("m") = wm * d;
        c.v("q") = wq * d;
        c.cm.apply(c.x, c.b.pool());
        for (const char* n : {"p", "n", "m", "q"}) CHECK(std::abs(c.v(n)) <= 1e-12);
    }
}

TEST_CASE("island_cm: a resistor from a loose node into another island refuses both", "[island_cm]") {
    Row c;
    core(c.b, "a", true);
    core(c.b, "b", true);
    c.b.add_inductor("La", "pa", "qa", 1.0);
    c.b.add_resistor("Rga", "qa", "gnd", 1e6);
    c.b.add_inductor("Lb", "pb", "qb", 1.0);
    c.b.add_resistor("Rgb", "qb", "gnd", 1e6);
    c.b.add_resistor("Rab", "qa", "qb", 1e3);
    core(c.b, "c", true);   // an island elsewhere: still taken
    c.setup();
    REQUIRE(c.on);
    for (const char* n : {"pa", "na", "qa", "pb", "nb", "qb"}) CHECK(c.sn(n) < 0);
    CHECK(c.sn("pc") >= 0);
}

TEST_CASE("island_cm: an island that cannot be shifted leaves the others shifted", "[island_cm]") {
    // A: qa reaches its core only through a diode with g_off = 0 (OFF): w_qa = 0, and A's
    // shift equation is 0 = sum. B: an ordinary loose-node island. B is still shifted.
    for (const bool unheld : {false, true}) {
        Row c;
        core(c.b, "a", false);
        c.b.add_inductor("La", "pa", "qa", 1.0);
        c.b.add_resistor("Rga", "qa", "gnd", 1e6);
        c.b.add_diode("Da", "na", "qa", 1e3, 0.0);
        core(c.b, "b", true);
        c.b.add_inductor("Lb", "pb", "qb", 1.0);
        c.b.add_resistor("Rgb", "qb", "gnd", 1e6);
        c.setup();
        REQUIRE(c.on);
        REQUIRE(c.sn("pa") >= 0);
        REQUIRE(c.sn("pb") >= 0);
        c.v("pa") = c.v("na") = 0.3;
        c.v("pb") = c.v("nb") = 0.2;
        topology::SwitchStateMask m(c.b.graph().num_switches());   // Da OFF
        // unheld: B's inductor left unpinned on the row (and A singular): neither shifted
        std::vector<char> uh(c.cm.u_ind.size(), 0);
        for (Size i = 0; i < uh.size(); ++i) uh[i] = unheld && c.cm.u_ind[i] == c.b.branch_id_of("Lb");
        c.cm.apply(c.x, c.b.pool(), nullptr, &m, &uh);
        CHECK(c.v("pa") == 0.3);
        CHECK(c.v("na") == 0.3);
        CHECK(c.v("qa") == 0.0);
        CHECK(std::abs(c.v("pb") - (unheld ? 0.2 : 0.0)) <= 1e-12);
        CHECK(std::abs(c.v("nb") - (unheld ? 0.2 : 0.0)) <= 1e-12);
        CHECK(c.v("qb") == 0.0);
    }
}

TEST_CASE("island_cm: a diode the shift leaves on its forbidden side is flipped in the row", "[island_cm]") {
    // qa reaches its core only through Da (na -> qa) and a 1 MOhm tie; the row lost the
    // island's common mode by 0.3 V with Da OFF. Shifted, na - qa would read +0.3 V on an OFF
    // diode (V_th = 0): Da is turned ON in the row's mask and the island is still shifted.
    Row c;
    core(c.b, "a", true);
    c.b.add_inductor("La", "pa", "qa", 1.0);
    c.b.add_resistor("Rga", "qa", "gnd", 1e6);
    c.b.add_diode("Da", "na", "qa", 1e3, 1e-9);
    c.setup();
    REQUIRE(c.on);
    c.v("pa") = c.v("na") = 0.3;
    c.v("qa") = -0.3;   // the U node 0.3 V below: Da forward by 0.6 V before the shift
    topology::SwitchStateMask m(c.b.graph().num_switches());   // Da OFF
    const Size k = c.d->entries()[0].switch_idx;
    std::vector<char> uh(c.cm.u_ind.size(), 0);
    c.cm.apply(c.x, c.b.pool(), nullptr, &m, &uh, &m);
    CHECK(m.get(k));
    // the shifted row: Da ON (na - qa = i/g_on >= 0) and the island's sum met (|v| far below 0.3)
    CHECK(c.v("na") - c.v("qa") >= -1e-12);
    CHECK(std::abs(c.v("pa")) < 0.3);
}

TEST_CASE("island_cm: on a solved row a winding is one more link of its loose node", "[island_cm]") {
    // p -L- q, a tie on q, the row solved with the trapezoidal companion at dt (the variable-step
    // engine's rows: the winding's current free): w_q = G_L / (G_L + 1e-6), G_L = dt / (2 L(1 - k²));
    // dt = 0 is the held current (w_q = 0). A coupled winding reads L(1 - k²) (its other winding's
    // terminals held).
    for (const bool coupled : {false, true}) {
        for (const Real dt : {0.0, 2e-6, 2e-3}) {
            Row c;
            core(c.b, "", true);
            if (coupled) {
                c.b.add_transformer("T", "a", "gnd", "p", "q", 1.0, 1.0, 0.6);
                c.b.add_resistor("Ra", "a", "gnd", 1.0);
            } else {
                c.b.add_inductor("L", "p", "q", 1.0);
            }
            c.b.add_resistor("Rg", "q", "gnd", 1e6);
            pwl::HistoryState h(c.b.graph(), c.b.pool());
            c.d = std::make_unique<pwl::DiodeEventState>(c.b.graph(), c.b.pool());
            c.on = c.cm.setup(c.b.graph(), c.b.pool(), h, *c.d, nullptr, nullptr, true, true, true);
            c.x = Vector::Zero(static_cast<Index>(c.b.pool().state_size(c.b.graph())));
            REQUIRE(c.on);
            const Real gl = dt / (2 * (coupled ? 1.0 - 0.36 : 1.0)), w = gl / (gl + 1e-6), d = 0.75;
            c.v("p") = c.v("n") = d;
            c.v("q") = w * d;
            // the winding's current carries the loss its companion row reads (p to q)
            REQUIRE(c.cm.u_ind_iv.size() == 1);
            const Index iv = c.cm.u_ind_iv[0];
            REQUIRE(iv >= 0);
            c.x[iv] = gl * (d - w * d);
            c.cm.apply(c.x, c.b.pool(), nullptr, nullptr, nullptr, nullptr, dt);
            for (const char* n : {"p", "n", "q"}) CHECK(std::abs(c.v(n)) <= 1e-12);
            CHECK(std::abs(c.x[iv]) <= 1e-18);
        }
    }
}

TEST_CASE("island_cm: a saturable winding on a loose node refuses its island on solved rows", "[island_cm]") {
    Row c;
    core(c.b, "", true);
    c.b.add_saturable_inductor("L", "p", "q", 1.0, 0.1, 0.5);
    c.b.add_resistor("Rg", "q", "gnd", 1e6);
    pwl::HistoryState h(c.b.graph(), c.b.pool());
    c.d = std::make_unique<pwl::DiodeEventState>(c.b.graph(), c.b.pool());
    std::vector<std::string> notes;
    CHECK_FALSE(c.cm.setup(c.b.graph(), c.b.pool(), h, *c.d, nullptr, &notes, true, true, true));
    REQUIRE(notes.size() == 1);
    CHECK(notes[0].find("inductor 'L' (saturable") != std::string::npos);
}
