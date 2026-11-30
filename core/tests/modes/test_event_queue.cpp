// add-unified-event-queue task 2.3: the queue's merge, its order at one
// instant, its integer-counter times and its half-open run window.

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "pulsim/events/event_queue.hpp"
#include "pulsim/sources/native_pwm_switch_fn.hpp"

using pulsim::Real;
using namespace pulsim::events;

namespace {
constexpr Real kInf = std::numeric_limits<Real>::infinity();

// Drains every event of `q` in [t0, t_end) by jumping to the next landing.
std::vector<TimeEvent> drain(EventQueue& q, Real tol = 0) {
    std::vector<TimeEvent> out;
    for (Real t = q.next_landing(); t < kInf; t = q.next_landing()) {
        for (const auto& e : q.take_due(t, tol)) {
            out.push_back(e);
        }
    }
    return out;
}
}  // namespace

TEST_CASE("periodic source: k-th event is t0 + offset + k*T, half-open run",
          "[event_queue]") {
    EventQueue q;
    const auto a = q.add_periodic(Kind::ControlTick, Rate{5e-4});        // 2 kHz
    const auto b = q.add_periodic(Kind::ControlTick, Rate{5e-5, 1e-5});  // 20 kHz, offset
    q.start(0.0, 20e-3);
    const auto ev = drain(q);
    // ceil((t_end - t0 - offset)/T): 40 and ceil(19.99e-3/5e-5) = 400.
    CHECK(q.taken(a) == 40);
    CHECK(q.taken(b) == 400);
    CHECK(ev.size() == 440);
    std::size_t bad = 0;
    for (const auto& e : ev) {
        const Real T = e.source == a ? 5e-4 : 5e-5;
        const Real direct = (e.source == a ? 0.0 : 1e-5)
            + static_cast<Real>(e.ordinal) * T;
        bad += (e.t != q.periodic_time(e.source, e.ordinal)
                || std::abs(e.t - direct) > 1e-12 * T || !(e.t < 20e-3));
    }
    CHECK(bad == 0);
    CHECK(ev.front().t == 0.0);
}

TEST_CASE("a tick exactly at t_end does not fire", "[event_queue]") {
    EventQueue q;
    const auto a = q.add_periodic(Kind::ControlTick, Rate{0.25});
    q.start(0.0, 1.0);
    drain(q);
    CHECK(q.taken(a) == 4);   // 0, .25, .5, .75 — not 1.0
}

TEST_CASE("no drift: event k equals the direct product after 1e6 takes",
          "[event_queue]") {
    EventQueue q;
    const Real T = 1e-5;   // 100 kHz
    const Real t0 = 0.125;
    const auto a = q.add_periodic(Kind::GateEdge, Rate{T});
    q.start(t0, kInf);
    // The reference is computed by the queue's own formula through
    // periodic_time (same expression, same compiler contraction): what is
    // tested is that taking events never accumulates. Compared to 1e-9 of
    // a period against an independent product (contraction differs by an
    // ulp at most).
    Real accumulated = t0;
    Real worst_acc = 0.0;
    std::uint64_t mismatches = 0;
    for (std::uint64_t k = 0; k < 1'000'000; ++k) {
        const Real t = q.next_landing();
        const auto ev = q.take_due(t, 0.0);
        if (ev.size() != 1 || ev[0].ordinal != k
            || ev[0].t != q.periodic_time(a, k)
            || std::abs(ev[0].t - (t0 + static_cast<Real>(k) * T)) > 1e-9 * T) {
            ++mismatches;
        }
        if (!ev.empty()) {
            worst_acc = std::max(worst_acc, std::abs(accumulated - ev[0].t));
        }
        accumulated += T;
    }
    CHECK(mismatches == 0);
    // The test can tell: summing T drifts (by far more than an ulp of t).
    CHECK(worst_acc > 1e-15);
    // 1e7 periods: the k-th event is still the product (to 4 ulp).
    const Real t7 = t0 + 1e7 * T;
    CHECK(std::abs(q.periodic_time(a, 10'000'000) - t7)
          <= 4 * std::numeric_limits<Real>::epsilon() * t7);
}

TEST_CASE("simultaneous events come out in Kind order, then registration",
          "[event_queue]") {
    EventQueue q;
    // Registered out of Kind order, two ticks interleaved.
    const auto end = q.add_once(Kind::EndOfRun, 1.0);
    const auto bp = q.add_periodic(Kind::SourceBreakpoint, Rate{0.5});
    const auto gate = q.add_periodic(Kind::GateEdge, Rate{0.25});
    const auto tick1 = q.add_periodic(Kind::ControlTick, Rate{0.5});
    const auto sample = q.add_periodic(Kind::OutputSample, Rate{0.5});
    const auto tick0 = q.add_periodic(Kind::ControlTick, Rate{1.0 / 3.0});
    q.start(0.0, 2.0);
    const auto ev = q.take_due(0.0, 0.0);
    REQUIRE(ev.size() == 5);
    CHECK(ev[0].source == tick1);   // ticks in registration order:
    CHECK(ev[1].source == tick0);             // tick1 was registered first
    CHECK(ev[2].source == gate);
    CHECK(ev[3].source == bp);
    CHECK(ev[4].source == sample);  // D9: samples last
    // At t = 1: tick1, tick0 (k=3: 1/3*3 rounds to 1.0), gate, breakpoint,
    // end, sample — every kind at one instant.
    const Real t1 = q.periodic_time(tick0, 3);
    CHECK(std::abs(t1 - 1.0) < 1e-15);
    while (q.next_landing() < 1.0 - 1e-12) {
        q.take_due(q.next_landing(), 0.0);
    }
    const auto at1 = q.take_due(1.0, 1e-12);
    REQUIRE(at1.size() == 6);
    CHECK(at1[0].source == tick1);
    CHECK(at1[1].source == tick0);
    CHECK(at1[2].kind == Kind::GateEdge);
    CHECK(at1[3].kind == Kind::SourceBreakpoint);
    CHECK(at1[4].source == end);
    CHECK(at1[5].kind == Kind::OutputSample);
}

TEST_CASE("output samples: a grid and a user list, last at an instant, "
          "never moving a gate source", "[event_queue]") {
    // add-unified-event-queue 10.1 / D9.
    EventQueue q;
    const std::vector<Real> user{0.1, 0.25, 0.25 + 1e-3, 0.7};
    const auto list = q.add_function(Kind::OutputSample, [&user](Real t) {
        const auto it = std::upper_bound(user.begin(), user.end(), t);
        return it == user.end() ? kInf : *it;
    }, /*lands=*/false);
    const auto grid = q.add_periodic(Kind::OutputSample, Rate{0.25}, false);
    const auto gate = q.add_function(Kind::GateEdge, [](Real t) {
        return std::floor(t / 0.25 + 1.0) * 0.25;   // edges on the grid
    });
    const auto mon = q.add_periodic(Kind::Monitor, Rate{0.25}, false);
    q.start(0.0, 1.0);
    // samples do not land: the landing is the gate's edge
    CHECK(q.next_after(list, 0.0) == 0.1);
    CHECK(q.next_after(gate, 0.0) == 0.25);
    CHECK(q.next_landing() == 0.25);
    q.take_due(0.0, 0.0);
    const auto at01 = q.take_due(0.1, 0.0);   // a sample alone
    REQUIRE(at01.size() == 1);
    CHECK(at01[0].source == list);
    CHECK(q.pending(gate) == 0.25);   // taking a sample moved no edge
    CHECK(q.next_landing() == 0.25);
    const auto at = q.take_due(0.25, 0.0);
    REQUIRE(at.size() == 4);
    CHECK(at[0].source == gate);
    CHECK(at[1].source == mon);
    CHECK(at[2].source == list);    // samples last, in registration order
    CHECK(at[3].source == grid);
    // a sample that is not due stays pending
    CHECK(q.next_after(list, 0.25) == 0.25 + 1e-3);
    // the half-open grid: 0, 0.25, 0.5, 0.75 (not t_end); the list: 4
    for (Real t : {0.251, 0.5, 0.7, 0.75}) {
        q.take_due(t, 0.0);
    }
    CHECK(q.taken(grid) == 4);
    CHECK(q.taken(list) == 4);
    q.take_due(1.0, 0.0);              // t_end: no grid sample there
    CHECK(q.taken(grid) == 4);
    CHECK(q.taken(Kind::OutputSample) == 8);
}

TEST_CASE("take_due honours the kind mask and the tolerance", "[event_queue]") {
    EventQueue q;
    const auto tick = q.add_periodic(Kind::ControlTick, Rate{1.0});
    const auto gate = q.add_periodic(Kind::GateEdge, Rate{1.0});
    q.start(0.0, 10.0);
    // Only ticks: the gate event at 0 stays pending.
    auto ev = q.take_due(0.0, 0.0, kind_bit(Kind::ControlTick));
    REQUIRE(ev.size() == 1);
    CHECK(ev[0].source == tick);
    CHECK(q.pending(gate) == 0.0);
    // 1 - 1e-9 is due at tol 1e-8, not at tol 1e-10.
    CHECK(q.take_due(1.0 - 1e-9, 1e-10, kind_bit(Kind::ControlTick)).empty());
    ev = q.take_due(1.0 - 1e-9, 1e-8, kind_bit(Kind::ControlTick));
    REQUIRE(ev.size() == 1);
    CHECK(ev[0].t == 1.0);
    CHECK(q.pending(tick) == 2.0);
}

TEST_CASE("function source: lazy refresh, invalidate, refill from event time",
          "[event_queue]") {
    int calls = 0;
    const std::vector<Real> edges{0.1, 0.3, 0.5, 0.7, 0.9};
    auto next = [&](Real t) {
        ++calls;
        for (const Real e : edges) {
            if (e > t) return e;
        }
        return kInf;
    };
    EventQueue q;
    const auto g = q.add_function(Kind::GateEdge, next);
    q.start(0.0, 1.0);
    CHECK(q.pending(g) == kInf);           // nothing fetched yet
    CHECK(q.next_after(g, 0.0) == 0.1);
    CHECK(calls == 1);
    CHECK(q.next_after(g, 0.05) == 0.1);   // cached: still after t
    CHECK(calls == 1);
    CHECK(q.next_after(g, 0.1) == 0.3);    // stale at its own time: refetch
    CHECK(calls == 2);
    q.invalidate(g);
    CHECK(q.next_after(g, 0.2) == 0.3);
    CHECK(calls == 3);
    const auto ev = q.take_due(0.3, 0.0);
    REQUIRE(ev.size() == 1);
    CHECK(ev[0].ordinal == 0);
    CHECK(q.pending(g) == 0.5);            // refilled from the event's time
}

TEST_CASE("located source: holds the located time until passed",
          "[event_queue]") {
    EventQueue q;
    const auto g = q.add_located(Kind::GateEdge);
    q.start(0.0, 1.0);
    CHECK(q.next_after(g, 0.0) == kInf);
    q.locate(g, 0.25);
    CHECK(q.next_after(g, 0.1) == 0.25);
    CHECK(q.next_landing() == 0.25);
    CHECK(q.next_after(g, 0.25) == kInf);   // reached: dropped
    q.locate(g, 0.5);
    q.invalidate(Kind::GateEdge);
    CHECK(q.next_after(g, 0.3) == kInf);
}

TEST_CASE("a source that does not land is not a landing", "[event_queue]") {
    EventQueue q;
    q.add_periodic(Kind::OutputSample, Rate{0.1}, /*lands=*/false);
    const auto e = q.add_once(Kind::EndOfRun, 1.0);
    q.start(0.0, 1.0);
    CHECK(q.next_landing() == 1.0);
    CHECK(q.next_of(Kind::OutputSample) == 0.0);
    CHECK(q.next_of(Kind::EndOfRun) == 1.0);
    CHECK(q.take_due(1.0, 0.0, kind_bit(Kind::EndOfRun))[0].source == e);
    CHECK(q.next_of(Kind::EndOfRun) == kInf);
}

TEST_CASE("next_of_any: the earliest pending event of the masked kinds, no "
          "refresh", "[event_queue]") {
    EventQueue q;
    const auto tick = q.add_periodic(Kind::ControlTick, Rate{0.25, 0.125});
    q.add_periodic(Kind::Monitor, Rate{0.25, 0.0625}, /*lands=*/false);
    const auto g = q.add_located(Kind::GateEdge);
    q.add_once(Kind::EndOfRun, 1.0);
    q.start(0.0, 1.0);
    const auto tm = kind_bit(Kind::ControlTick) | kind_bit(Kind::Monitor);
    CHECK(q.next_of_any(tm) == 0.0625);                       // a non-landing kind counts
    CHECK(q.next_of_any(kind_bit(Kind::ControlTick)) == q.next_of(Kind::ControlTick));
    CHECK(q.next_of_any(0) == kInf);                          // empty mask
    CHECK(q.next_of_any(kind_bit(Kind::GateEdge)) == kInf);   // located, not yet found
    q.locate(g, 0.03125);
    CHECK(q.next_of_any(tm) == 0.0625);                       // outside the mask
    CHECK(q.next_of_any(tm | kind_bit(Kind::GateEdge)) == 0.03125);
    q.take_due(0.125, 0.0, kind_bit(Kind::Monitor));          // monitor 0.0625 -> 0.3125
    CHECK(q.next_of_any(tm) == 0.125);
    q.take_due(0.125, 0.0, kind_bit(Kind::ControlTick));      // tick 0.125 -> 0.375
    CHECK(q.next_of_any(tm) == 0.3125);
    CHECK(q.pending(tick) == 0.375);
    CHECK(q.next_of_any(kAllKinds) == 0.03125);
}

TEST_CASE("bad rates are refused", "[event_queue]") {
    EventQueue q;
    CHECK_THROWS_AS(q.add_periodic(Kind::ControlTick, Rate{0.0}),
                    std::invalid_argument);
    CHECK_THROWS_AS(q.add_periodic(Kind::ControlTick, Rate{-1.0}),
                    std::invalid_argument);
    CHECK_THROWS_AS(q.add_periodic(Kind::ControlTick, Rate{kInf}),
                    std::invalid_argument);
    CHECK_THROWS_AS(q.add_periodic(Kind::ControlTick, Rate{1.0, -0.5}),
                    std::invalid_argument);
}

TEST_CASE("restart re-arms every source and resets the counters",
          "[event_queue]") {
    EventQueue q;
    const auto a = q.add_periodic(Kind::ControlTick, Rate{0.5});
    q.start(0.0, 2.0);
    drain(q);
    CHECK(q.taken(a) == 4);
    q.start(10.0, 11.0);
    CHECK(q.taken(a) == 0);
    CHECK(q.next_landing() == 10.0);
    drain(q);
    CHECK(q.taken(a) == 2);
}

TEST_CASE("invalidate leaves periodic and one-shot sources alone; an oracle "
          "stuck at its own event is not re-taken", "[event_queue]") {
    EventQueue q;
    const auto tick = q.add_periodic(Kind::ControlTick, Rate{0.5});
    const auto end = q.add_once(Kind::EndOfRun, 1.0);
    const auto stuck = q.add_function(Kind::GateEdge, [](Real) { return 0.25; });
    q.start(0.0, 1.0);
    q.invalidate(tick);
    q.invalidate(end);
    CHECK(q.next_of(Kind::ControlTick) == 0.0);
    CHECK(q.next_of(Kind::EndOfRun) == 1.0);
    CHECK(q.next_after(stuck, 0.0) == 0.25);
    CHECK(q.take_due(0.25, 0.0, kind_bit(Kind::GateEdge)).size() == 1);
    CHECK(q.pending(stuck) == kInf);   // 0.25 is not after its own event
    CHECK(q.take_due(0.25, 0.0, kind_bit(Kind::GateEdge)).empty());
}

// ---- a short pulse at a period boundary (the exact engine's dropped
// edge pair: a PWM at D = 1 - 1e-7 lost both edges and gave 0 W) --------
namespace {
// Walks a gate source the way an engine does: land on the next edge,
// take what is due there (every call until empty), repeat.
std::vector<Real> walk_edges(EventQueue& q, std::uint32_t g, Real t_end,
                             Real tol) {
    std::vector<Real> out;
    Real t = 0.0;
    while (true) {
        const Real e = q.next_after(g, t);
        if (!(e < t_end)) break;
        t = e;
        for (auto ev = q.take_due(t, tol); !ev.empty();
             ev = q.take_due(t, tol)) {
            for (const auto& x : ev) out.push_back(x.t);
        }
    }
    return out;
}
}  // namespace

TEST_CASE("both edges of a pulse shorter than the tolerance come out, in "
          "order, at their own instants", "[event_queue]") {
    const Real T = 1e-5;
    const pulsim::sources::NativePwm2Switch pwm(T, 1.0 - 1e-7, 2);
    for (const Real tol : {0.0, 1e-15, 1e-11}) {   // pulse is ~1e-12 s
        EventQueue q;
        const auto g = q.add_function(
            Kind::GateEdge, [&](Real t) { return pwm.next_edge_after(t); });
        q.start(0.0, 1.0);
        // Ends mid-period: an edge within tol of the last landing is due
        // there and taken with it (3T would ride with 3T - 1e-12).
        const auto e = walk_edges(q, g, 2.5 * T, tol);
        INFO("tol = " << tol);
        // D*T, T, T + D*T, 2T: the pair at every boundary.
        REQUIRE(e.size() == 4);
        CHECK(std::is_sorted(e.begin(), e.end()));
        CHECK(std::adjacent_find(e.begin(), e.end()) == e.end());
        for (std::size_t i = 0; i < e.size(); ++i) {
            CHECK(e[i] == pwm.next_edge_after(i == 0 ? 0.0 : e[i - 1]));
        }
        // Each edge changes the mask (no edge is a no-op or merged away).
        // Compared at interval midpoints: pwm_phase snaps 64 ulps, so one
        // ulp before an edge already reads the post-edge mask.
        std::vector<Real> b{0.0};
        b.insert(b.end(), e.begin(), e.end());
        b.push_back(pwm.next_edge_after(e.back()));
        for (std::size_t i = 1; i + 1 < b.size(); ++i) {
            CHECK(!(pwm(0.5 * (b[i - 1] + b[i])) == pwm(0.5 * (b[i] + b[i + 1]))));
        }
    }
}

TEST_CASE("a one-ulp pulse at a period boundary keeps both edges in order",
          "[event_queue]") {
    // Edges at k*T - 1ulp and k*T (k = 1..1000): the shortest pulse a
    // double can hold. The queue takes events by identity, never merges
    // two events of one source by time.
    const Real T = 1e-5;
    auto next = [T](Real t) {
        const Real k = std::floor(t / T);
        for (Real kk = k; kk <= k + 2; kk += 1) {
            const Real hi = kk * T;
            const Real lo = std::nextafter(hi, 0.0);
            if (lo > t) return lo;
            if (hi > t) return hi;
        }
        return kInf;
    };
    EventQueue q;
    const auto g = q.add_function(Kind::GateEdge, next);
    q.start(0.0, 1.0);
    const auto e = walk_edges(q, g, 1000.5 * T, /*tol=*/1e-12);
    REQUIRE(e.size() == 2000);
    std::size_t bad = 0;
    for (std::size_t i = 0; i + 1 < e.size(); i += 2) {
        bad += !(e[i] < e[i + 1]) || e[i + 1] != std::nextafter(e[i], kInf);
    }
    CHECK(bad == 0);
}

TEST_CASE("a periodic source with an origin resumes on the original grid",
          "[event_queue]") {
    // Uninterrupted run from 0 vs a run resumed at an instant between two
    // ticks (and at one exactly on a tick): same instants, same k.
    const Real T = 1e-4;
    auto ticks = [&](Real t0, Real t_end, Real origin) {
        EventQueue q;
        q.add_periodic(Kind::ControlTick, Rate{T, 0.0, origin});
        q.start(t0, t_end);
        std::vector<std::pair<Real, std::uint64_t>> out;
        for (auto ev = q.take_due(kInf, 0.0); !ev.empty();
             ev = q.take_due(kInf, 0.0)) {
            for (const auto& e : ev) out.emplace_back(e.t, e.ordinal);
        }
        return out;
    };
    const auto full = ticks(0.0, 1.9e-3, std::numeric_limits<Real>::quiet_NaN());
    REQUIRE(full.size() == 19);
    for (const Real t_res : {1.53e-3, 16 * T, std::nextafter(16 * T, 0.0)}) {
        const auto res = ticks(t_res, 1.9e-3, 0.0);
        std::vector<std::pair<Real, std::uint64_t>> want;
        for (const auto& e : full) {
            if (e.first >= t_res) want.push_back(e);
        }
        INFO("resumed at " << t_res);
        CHECK(res == want);              // bit-equal instants, same k
    }
    // Without the origin the resumed run ticks on its own grid.
    CHECK(ticks(1.53e-3, 1.9e-3, std::numeric_limits<Real>::quiet_NaN())
              .front().first == 1.53e-3);
    EventQueue bad;
    CHECK_THROWS_AS(bad.add_periodic(Kind::ControlTick, Rate{T, 0.0, kInf}),
                    std::invalid_argument);
}

TEST_CASE("a periodic source reports its grid origin and next k for a snapshot",
          "[event_queue]") {
    EventQueue q;
    const auto a = q.add_periodic(Kind::ControlTick, Rate{1e-4, 2e-5});
    const auto b = q.add_periodic(Kind::ControlTick, Rate{3e-4, 0.0, 0.0});
    q.start(1e-3, 2e-3);                 // a: origin NaN = t0; b: origin 0
    CHECK(q.grid_origin(a) == 1e-3);
    CHECK(q.grid_origin(b) == 0.0);
    CHECK(q.next_k(a) == 0);
    CHECK(q.next_k(b) == 4);             // first 0 + k*3e-4 >= 1e-3
    (void)q.take_due(1.2e-3, 1e-12);     // b's k = 4 at 1.2e-3 (a's 1.02e-3 too)
    CHECK(q.next_k(b) == 5);
    CHECK(q.next_k(a) == 1);
}

TEST_CASE("a closed_end rate fires at t_end too; a resume does not repeat it",
          "[event_queue]") {
    Rate closed{0.25};
    closed.closed_end = true;
    EventQueue q;
    const auto a = q.add_periodic(Kind::ControlTick, closed);
    const auto b = q.add_periodic(Kind::ControlTick, Rate{0.25});
    q.start(0.0, 1.0);
    drain(q);
    CHECK(q.taken(a) == 5);   // 0, .25, .5, .75 and 1.0
    CHECK(q.taken(b) == 4);   // the default stays half-open
    // the resumed run on the same grid starts past it
    Rate resumed = closed;
    resumed.origin = 0.0;
    resumed.k0 = q.next_k(a);
    EventQueue r;
    const auto c = r.add_periodic(Kind::ControlTick, resumed);
    r.start(1.0, 2.0, 1e-12);
    const auto ev = drain(r, 1e-12);
    CHECK(r.taken(c) == 4);   // 1.25, 1.5, 1.75, 2.0
    REQUIRE(!ev.empty());
    CHECK(ev.front().t == 1.25);
}
