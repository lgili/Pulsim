"""pwl: user schedules with several switches whose states lag their reported edges.

Each leg is a complementary switch pair driving L + R from V; its on-time follows
from V * t_on = L * (i(c) - i(a)) + (R + R_on) * integral(i), exact to ~1e-12 on an
exact schedule. Each leg's state lags its edges by its own constant (early or late),
below 0.45 of the smallest gap between any two reported edges (the documented
in-limit region). A read just short of the next reported edge took another leg's
early flip as this edge's and held it: duty error up to 0.64 of the run (3.1.0:
at most 0.0153, about one step per edge).
"""

from __future__ import annotations

import bisect
import math
import random
import warnings

import numpy as np
import pytest

import pulsim as p

V, R, RON, L = 20.0, 10.0, 1e-3, 10e-3
TEND, DT = 2e-4, 1e-6
# released 3.1.0's worst duty error over 200 such random schedules (it errs by
# about one step per edge); a regression above it is what this test catches
BOUND_310 = 0.0153


def _circuit(n):
    b = p.CircuitBuilder()
    b.add_voltage_source("V1", "bus", "0", V)
    for k in range(n):
        b.add_switch(f"H{k}", "bus", f"x{k}", 1e3, 1e-9)
        b.add_switch(f"L{k}", f"x{k}", "0", 1e3, 1e-9)
        b.add_inductor(f"Ld{k}", f"x{k}", f"o{k}", L)
        b.add_resistor(f"R{k}", f"o{k}", "0", R)
    return b


class _LagSched:
    """Leg k toggles at edges[k] (starts OFF), its state read lag[k] late (< 0 early);
    the oracle reports the union of the edges."""

    def __init__(self, b, edges, lag, oracle=None):
        self.hi = [b.switch_index_of(f"H{k}") for k in range(len(edges))]
        self.lo = [b.switch_index_of(f"L{k}") for k in range(len(edges))]
        self.ns = b.graph.num_switches
        self.edges, self.lag = edges, lag
        self.rep = sorted(x for e in edges for x in e)
        self.oracle = oracle

    def __call__(self, t):
        m = p.SwitchStateMask(self.ns)
        for k, e in enumerate(self.edges):
            g = bisect.bisect_right(e, t - self.lag[k]) % 2 == 1
            m.set(self.hi[k], g)
            m.set(self.lo[k], not g)
        return m

    def next_edge_after(self, t):
        j = bisect.bisect_right(self.rep, t)
        r = self.rep[j] if j < len(self.rep) else math.inf
        return self.oracle(t, r) if self.oracle else r


def _on_time(edges, c):
    tot, on, last = 0.0, False, 0.0
    for e in edges:
        if e >= c:
            break
        if on:
            tot += e - last
        last, on = e, not on
    return tot + (c - last if on else 0.0)


def _errors(edges, lag, oracle=None):
    b = _circuit(len(edges))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, TEND, DT, engine="pwl", switch_fn=_LagSched(b, edges, lag, oracle))
    t = np.asarray(r.times)
    out = []
    for k, e in enumerate(edges):
        i = np.asarray(r.i(f"Ld{k}"))
        meas = (L * (np.interp(TEND, t, i) - i[0])
                + (R + RON) * r.avg(f"i(Ld{k})", 0.0, TEND) * TEND) / V
        out.append((meas - _on_time(e, TEND)) / TEND)
    return out


def _random_schedule(seed, signs):
    rng = random.Random(1000 + seed)
    nl = rng.choice((2, 2, 3))
    edges = [sorted(rng.uniform(5e-6, TEND - 5e-6) for _ in range(rng.randint(2, 12)))
             for _ in range(nl)]
    allr = sorted(x for e in edges for x in e)
    gap = min(b - a for a, b in zip(allr, allr[1:]))
    lim = min(0.45 * gap, allr[0] / 3, (TEND - allr[-1]) / 3, 3 * DT)
    sg = {"random": [rng.choice((-1, 1)) for _ in range(nl)],
          "alternate": [(-1) ** k for k in range(nl)],
          "alternate_rev": [-((-1) ** k) for k in range(nl)],
          "late": [1] * nl, "early": [-1] * nl}[signs]
    return edges, [s * rng.uniform(0.05, 1.0) * lim for s in sg]


@pytest.mark.parametrize("signs", ["random", "alternate", "alternate_rev", "late", "early"])
def test_legs_lagging_their_edges_read_the_duty_within_one_step(signs):
    worst = max(abs(e) for sd in range(12) for e in _errors(*_random_schedule(sd, signs)))
    assert worst <= BOUND_310


def test_two_legs_lagging_in_opposite_directions():
    # leg 0 early 0.3 step (first edge 0.73 step), leg 1 late 0.5 step: 3.1.0 is
    # exact here; the read short of the next edge lost 36 of leg 0's 72 us
    P, D = 5e-5, 0.3612
    e0 = sorted([k * P + 7.3e-7 for k in range(5)] + [k * P + 7.3e-7 + D * P for k in range(5)])
    e1 = sorted([k * P + 2.1e-5 for k in range(5)] + [k * P + 2.1e-5 + 0.5 * P for k in range(5)])
    errs = _errors([e0, e1], [-0.3 * DT, 0.5 * DT])
    assert max(abs(e) for e in errs) < 1e-9


@pytest.mark.parametrize("lag", [1.5, 2.5, 8.9])
def test_the_last_edge_is_not_held_when_its_state_is_late(lag):
    # +inf after the last edge means no more edges: the state after it holds
    P, D = 5e-5, 0.3612
    edges = [sorted([k * P + 20.73e-6 for k in range(4)] + [k * P + 20.73e-6 + D * P for k in range(4)])]
    errs = _errors(edges, [lag * DT])
    assert abs(errs[0]) < 1e-9


@pytest.mark.parametrize("bad", [
    lambda t, r: math.nan,
    lambda t, r: -math.inf,
    lambda t, r: t,
    lambda t, r: t - 1e-6,
])
def test_an_oracle_answer_that_is_no_later_instant_is_refused(bad):
    with pytest.raises(p.UnsupportedError, match="next_edge_after"):
        _errors([[2.0e-5, 5.0e-5]], [0.0], oracle=bad)


def test_an_oracle_answer_that_is_no_number_is_refused():
    with pytest.raises(ValueError, match="next_edge_after"):
        _errors([[2.0e-5, 5.0e-5]], [0.0], oracle=lambda t, r: None)
