"""The narrow-pulse diagnostic of an opaque gate on ``run_user_lti`` and on the
exact period map / periodic orbit (add-unified-event-queue 3.4).

Oracles: gates whose pulses are known in closed form; the orbit with the same
gate given ``next_edge_after`` (its edges declared, nothing sampled).
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import pulsim as p
from pulsim import _pulsim
from pulsim.dsed import run_user_lti

P, PH = 10e-6, 0.37e-6


class _RC:
    """x' = (u * mask - x) / tau: a user system whose masks are plain ints."""

    def __init__(self, tau=5e-6):
        self.tau, self._m = tau, 0

    def A_matrix(self):
        return np.array([[-1.0 / self.tau]])

    def b_vector(self, t):
        return np.array([10.0 * self._m / self.tau])

    def rhs(self, t, x):
        return self.A_matrix() @ x + self.b_vector(t)

    def current_mask(self):
        return self._m

    def set_mask(self, m):
        self._m = int(m)


def _user(w, integrator):
    def gate(t):   # ints, no next_edge_after: sampled through one indicator bit
        return 1 if (t >= PH and ((t - PH) % P) < w) else 0

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        r = run_user_lti(_RC(), gate, np.zeros(1), 40 * P, integrator=integrator)
    et = np.array([e["t"] for e in r["event_log"] if e["predicate_type"] == 0])
    return r, et, [str(x.message) for x in rec if "produced a gate pulse" in str(x.message)]


@pytest.mark.parametrize("integrator", ["rk45", "auto", "bdf2"])
def test_user_lti_pulse_wider_than_the_spacing_is_landed_and_not_counted(integrator):
    # 0.6 us > the 0.25 us spacing (dt_max 1e-5: 1 us windows, 4 samples)
    w = 0.6e-6
    r, et, msgs = _user(w, integrator)
    k = np.arange(40)
    an = np.sort(np.concatenate([PH + k * P, PH + k * P + w]))
    assert len(et) == len(an)
    # bisected to 1e-15 s; a missed edge would be >= w = 6e-7 s away
    assert np.max(np.abs(et - an)) < 1e-12
    assert r["n_gate_undersampled"] == 0
    assert r["gate_pulse_min"] == pytest.approx(w, rel=1e-6)
    assert r["gate_sample_spacing_max"] == pytest.approx(0.25e-6, rel=1e-12)
    assert not msgs


@pytest.mark.parametrize("integrator", ["rk45", "auto", "bdf2"])
def test_user_lti_seen_pulse_narrower_than_the_spacing_is_counted_and_warned(integrator):
    # 50 ns at 0.25 us spacing: seen only when the walking sample hits a pulse
    # (learning is off for a non-bit mask, so not every pulse is seen)
    w = 50e-9
    r, et, msgs = _user(w, integrator)
    assert len(et) >= 2
    assert r["n_gate_undersampled"] >= 1
    assert r["gate_pulse_min"] == pytest.approx(w, rel=1e-6)
    assert msgs and "run_user_lti" in msgs[0]


def _rc_builder():
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "a", "gnd", 10.0)
    b.add_mosfet("M", "a", "x")
    b.add_resistor("R", "x", "o", 100.0)
    b.add_capacitor("C", "o", "gnd", 1e-7)
    b.add_resistor("RL", "o", "gnd", 1e3)
    return b


def _orbit(w, declared):
    """Ten pulses of width w per 10 us period (1 us apart), on the exact orbit."""
    b = _rc_builder()
    n, i = b.graph.num_switches, b.switch_index_of("M")

    def gate(t):
        m = p.SwitchStateMask(n)
        m.set(i, t >= PH and ((t - PH) % 1e-6) < w)
        return m

    class Declared:
        def __call__(self, t):
            return gate(t)

        def next_edge_after(self, t):
            k = np.floor((t - PH) / 1e-6)
            for c in (PH + k * 1e-6, PH + k * 1e-6 + w, PH + (k + 1) * 1e-6):
                if c > t and c >= PH:
                    return float(c)
            return float(PH + (k + 1) * 1e-6 + w)

    cache = p.PwlStateSpaceCache(b.graph, b.pool)
    cache.build_lazy(P)
    ad = _pulsim._NativeCircuitBuilderAdapter(b, cache, None)
    ad.set_mask(gate(0.0))
    x0 = np.zeros(ad.n_state)
    fn = Declared() if declared else gate
    return ad, gate, _pulsim.dsed_periodic_orbit(ad, fn, x0, P)


def test_orbit_keeps_what_its_sampler_learned_and_reports_it():
    # DECISIONS 21: one sampler over the orbit's period runs. A single fresh
    # period run misses every 50 ns pulse (0.25 us spacing); the orbit's later
    # runs see all ten, and its orbit is the declared-edge orbit (3.33 V).
    # Forgetting between runs is the fixed point of fresh period maps: 300 of
    # them from 0 saw no pulse and settled at the no-pulse orbit, 2e-5 V.
    w = 50e-9
    ad, gate, o = _orbit(w, declared=False)
    _, _, ref = _orbit(w, declared=True)
    assert o["status"] == ref["status"] == "converged"
    assert len(o["period"]["events"]) == len(ref["period"]["events"]) == 20
    # both converge to rtol 1e-9 of a 3.33 V state
    assert o["x0"][0] == pytest.approx(ref["x0"][0], rel=1e-6)
    assert o["n_gate_undersampled"] >= 1
    assert o["gate_pulse_min"] == pytest.approx(w, rel=1e-6)
    assert "n_gate_undersampled" not in ref   # an oracle gate is never sampled
    # what the orbit's carry-over buys: one fresh period from the orbit's state
    # sees no pulse here and decays (3.0129 V measured; 3.33 V if it saw them)
    fresh = _pulsim.dsed_period_map(ad, gate, np.asarray(o["x0"]), P)
    if not fresh["events"]:
        assert fresh["x_end"][0] < 0.95 * o["x0"][0]
