"""pwl: user schedules with several switches whose states lag their reported edges.

Each leg is a complementary switch pair driving L + R from V; its on-time follows
from V * t_on = L * (i(c) - i(a)) + (R + R_on) * integral(i), exact to ~1e-12 on an
exact schedule. Each leg's state lags its edges by its own constant (early or late).
pwl reads such a state as 3.1.0 did, at the reported edges and the step samples
(about one step per lagging edge). Three unreleased attempts to recover the flip each
read some schedule worse than 3.1.0 (two legs sharing a reported instant, one late by
1e-15 s: duty -0.395 of the run; a lag past the gap: 0.23). The bounds are 3.1.0's
measured worst on these fixed seeds.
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
# 3.1.0's measured worst over _shared_schedule seeds 0..19 (0.01423)
BOUND_SHARED_310 = 0.0143
# (gap in steps, lagged leg, lag in gaps, 3.1.0's measured error rounded up): review
# 2026-12-16c MEDIUM 2, where an unreleased cure read 0.13 / 0.13 / 0.23 / 0.10
PAST_GAP_310 = [(2.0, 0, 1.05, 0.00121), (5.0, 1, 1.5, 0.0113), (5.0, 1, 2.5, 0.0321),
                (5.0, 0, -2.5, 0.00121), (2.0, 1, 0.75, 0.00121), (0.5, 0, 1.5, 0.00121)]
# (lag in steps, 3.1.0's measured error 0.0012 rounded up)
LAST_EDGE_310 = [(0.2, 0.00121), (0.5, 0.00121), (1.5, 0.00121), (2.5, 0.00121), (8.9, 0.00121)]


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


def _shared_schedule(seed):
    # legs share about 60 % of their reported instants (a full-bridge diagonal pair)
    rng = random.Random(1000 + seed)
    nl = rng.choice((2, 2, 3))
    edges = [sorted(rng.uniform(5e-6, TEND - 5e-6) for _ in range(rng.randint(2, 12)))]
    for _ in range(1, nl):
        own = [rng.uniform(5e-6, TEND - 5e-6) for _ in range(rng.randint(0, 8))]
        edges.append(sorted(set(own + [x for x in edges[0] if rng.random() < 0.6])))
    allr = sorted(set(x for e in edges for x in e))
    gap = min(b - a for a, b in zip(allr, allr[1:]))
    lim = min(0.45 * gap, allr[0] / 3, (TEND - allr[-1]) / 3, 3 * DT)
    return edges, [rng.choice((-1, 1)) * rng.uniform(0.05, 1.0) * lim for _ in range(nl)]


def test_legs_sharing_reported_instants_read_no_worse_than_3_1_0():
    worst = max(abs(e) for sd in range(20) for e in _errors(*_shared_schedule(sd)))
    assert worst <= BOUND_SHARED_310


@pytest.mark.parametrize("l0,l1", [(0.0, 1e-15), (0.0, 0.1e-6), (-0.1e-6, 0.1e-6), (1e-15, 0.0)])
def test_a_shared_instant_with_one_leg_late_keeps_both_flips(l0, l1):
    # both legs flip at 20.5 and 120.5 us, leg 1 also at 60.5 and 160.5 us: the late
    # leg lost its whole interval (-0.395) when the shared edge's late flip was dropped
    e0 = [20.5e-6, 120.5e-6]
    e1 = [20.5e-6, 60.5e-6, 120.5e-6, 160.5e-6]
    assert max(abs(e) for e in _errors([e0, e1], [l0, l1])) < 1e-9


_P = 5e-5
_BASE = sorted([k * _P + 20.73e-6 for k in range(4)] + [k * _P + 20.73e-6 + 0.3612 * _P for k in range(4)])


@pytest.mark.parametrize("gap,who,f,bound", PAST_GAP_310)
def test_a_lag_past_the_gap_reads_no_worse_than_3_1_0(gap, who, f, bound):
    # leg 1 is leg 0 shifted by `gap` steps; one leg lagged by f gaps (f < 0: early)
    lag = [0.0, 0.0]
    lag[who] = f * gap * DT
    errs = _errors([_BASE, [x + gap * DT for x in _BASE]], lag)
    assert max(abs(e) for e in errs) <= bound


def test_two_legs_lagging_in_opposite_directions():
    # leg 0 early 0.3 step (first edge 0.73 step), leg 1 late 0.5 step: 3.1.0 is
    # exact here; the read short of the next edge lost 36 of leg 0's 72 us
    P, D = 5e-5, 0.3612
    e0 = sorted([k * P + 7.3e-7 for k in range(5)] + [k * P + 7.3e-7 + D * P for k in range(5)])
    e1 = sorted([k * P + 2.1e-5 for k in range(5)] + [k * P + 2.1e-5 + 0.5 * P for k in range(5)])
    errs = _errors([e0, e1], [-0.3 * DT, 0.5 * DT])
    assert max(abs(e) for e in errs) < 1e-9


@pytest.mark.parametrize("lag,bound", LAST_EDGE_310)
def test_a_late_last_edge_reads_no_worse_than_3_1_0(lag, bound):
    # +inf after the last edge means no more edges
    assert abs(_errors([_BASE], [lag * DT])[0]) <= bound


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
