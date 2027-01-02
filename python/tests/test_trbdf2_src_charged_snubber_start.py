"""A series resonant converter whose high-side switch closes at t = 0 onto its charged snubber.

At t = 0 the 100 pF snubber across SH holds 100 V and SH closes: an inconsistent start. Before
the fix, engine='trbdf2' left the trajectory on its first 4 fs step (i(Lr) -2.7e9 A, node r1
1.96e20 V a few steps later) and returned an output average of 5.6e9 V; 3.1.0 and the
fixed-step engine read 47.47 V.
"""

import warnings

import numpy as np
import pytest

import pulsim as p

T_SW = 1 / 60e3
T_END = 0.4e-3


def _src():
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 200.0)
    for n, a, k in (("SH", "vin", "m"), ("SL", "m", "gnd")):
        b.add_switch(n, a, k, 1e3, 1e-9)
        b.add_diode("D" + n, k, a, 1e3, 1e-9)
        b.add_capacitor("C" + n, a, k, 100e-12)
    b.add_inductor("Lr", "m", "r1", 100e-6)
    b.add_capacitor("Cr", "r1", "r2", 47e-9)
    for n, a, k in (("R1", "r2", "o"), ("R2", "gnd", "o"), ("R3", "on", "r2"), ("R4", "on", "gnd")):
        b.add_diode(n, a, k, 1e3, 1e-9, V_f=0.7)
    b.add_capacitor("C", "o", "on", 22e-6)
    b.add_resistor("R", "o", "on", 20.0)
    b.add_resistor("Rt", "on", "gnd", 1e6)
    n_sw, sh, sl = b.graph.num_switches, b.switch_index_of("SH"), b.switch_index_of("SL")

    class Gate:
        def __call__(self, t):
            ph = (t / T_SW) % 1.0 + 1e-9
            ph = ph - 1.0 if ph >= 1.0 else ph
            m = p.SwitchStateMask(n_sw)
            m.set(sh, bool(ph < 0.48))
            m.set(sl, bool(0.5 <= ph < 0.98))
            return m

        def next_edge_after(self, t):
            k = np.floor(t / T_SW) - 1
            while True:
                for f in (0.0, 0.48, 0.5, 0.98):
                    te = (k + f) * T_SW
                    if te > t * (1 + 1e-12) + 1e-18:
                        return te
                k += 1

    return b, Gate()


def _run(**kw):
    b, fn = _src()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return p.simulate(b, t_end=T_END, switch_fn=fn, **kw)


def _avg(r):
    return float(r.avg("v(o)-v(on)", 0.3e-3, 0.4e-3))


@pytest.fixture(scope="module")
def reference():
    # fixed-step engine at two step sizes: they agree to ~1e-6 (47.4714 V); the band is 1 %
    a = [_avg(_run(engine="pwl", dt=dt)) for dt in (4e-9, 2e-9)]
    assert abs(a[0] - a[1]) < 1e-3 * abs(a[1])
    return a[1]


@pytest.mark.parametrize("kw", [{}, {"rtol": 1e-6}], ids=["default", "rtol1e-6"])
def test_trbdf2_charged_snubber_start_stays_on_the_trajectory(reference, kw):
    r = _run(engine="trbdf2", **kw)
    x = np.asarray(r.states)
    assert np.isfinite(x).all()
    # the blow-up read 1.96e20 V (node r1) and 5.6e9 V at the output. A sane run peaks at 738 V
    # (r1); the bound is loose because a zero-time event row in the DCM intervals, where the
    # resonant tank floats, can read a few kV on some ulp draws (4.1 kV on 1 of 61; not the start)
    t = np.asarray(r.times)
    for node in ("m", "r1", "r2", "o", "on"):
        assert np.abs(r.at(f"v({node})", t)).max() < 1e5, node
    assert abs(_avg(r) - reference) < 0.01 * abs(reference)
