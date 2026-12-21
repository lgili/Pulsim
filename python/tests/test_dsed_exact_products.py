"""wave 60: dsed readings from the exact flow, with and without a grid option.

A ring the stored rows do not resolve read its resistor loss wrong (Q = 500: -83 % without
a grid, -100 % at output_rtol=0), and the interval quadrature gave up silently above ~40
periods per row interval. Products of the state are now integrated in closed form in the
mode's eigenbasis (python/dsed_bindings.cpp, ModalQuad)."""
import gc
import math
import weakref
import warnings

import numpy as np
import pytest

import pulsim as p

RON = 1e-3


def _half_bridge_rlc(R, L, Cc, Tsw):
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 10.0)
    b.add_switch("SH", "vin", "a", 1.0 / RON, 1e-12)
    b.add_switch("SL", "a", "gnd", 1.0 / RON, 1e-12)
    b.add_resistor("R", "a", "m", R)
    b.add_inductor("L", "m", "n", L)
    b.add_capacitor("C", "n", "gnd", Cc)
    n, ih, il = b.graph.num_switches, b.switch_index_of("SH"), b.switch_index_of("SL")

    class Fn:
        def __call__(self, t):
            ph = (t / Tsw) % 1.0 + 1e-9
            ph = ph - 1.0 if ph >= 1.0 else ph
            m = p.SwitchStateMask(n)
            m.set(ih, bool(ph < 0.5))
            m.set(il, bool(ph >= 0.5))
            return m

        def next_edge_after(self, t):
            k = math.floor(t / Tsw) - 1
            while True:
                for bp in (0.0, 0.5):
                    e = (k + bp) * Tsw
                    if e > t * (1 + 1e-15) + 1e-18:
                        return float(e)
                k += 1
    return b, Fn()


def _ring_q500():
    """10 MHz, Q = 500 with the switch's R_on; it decays in ~16 us, Tsw = 400 us: each
    edge dissipates C V^2 / 2, split R : R_on."""
    L = 1e-6
    Cc = 1.0 / ((2 * math.pi * 1e7) ** 2 * L)
    R = 2 * math.pi * 1e7 * L / 500 - RON
    b, fn = _half_bridge_rlc(R, L, Cc, 4e-4)
    return b, fn, 1.6e-3, 2 * 0.5 * Cc * 100.0 * R / (R + RON) / 4e-4


@pytest.mark.parametrize("kw", [{}, {"output_rtol": 0.0}, {"dt": 1e-6}])
def test_unresolved_ring_resistor_loss(kw):
    # release: -83 % ({}), -100 % (output_rtol=0); the closed-form oracle itself is
    # within ~1e-5 (the switch's g_off and the edge decay): bound 1e-4
    b, fn, te, P = _ring_q500()
    r = p.simulate(b, te, engine="dsed", switch_fn=fn, **kw)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        got = float(r.avg("p(R)", te / 2, te))
    assert got == pytest.approx(P, rel=1e-4)
    loss = [e for e in p.device_loss_summary(b, r, switch_fn=fn, t_from=te / 2, t_to=te)
            if e["name"] == "R"][0]
    assert float(loss["P_avg"]) == pytest.approx(P, rel=1e-4)


def test_unresolved_ring_rms_current_matches_resolved_run():
    # the run without a grid (rows ~30 periods apart) against dt = 1e-8 (10 rows per
    # period, exact means on each); release read the no-grid rms 1.7 % low (lines)
    b, fn, te, _ = _ring_q500()
    r0 = p.simulate(b, te, engine="dsed", switch_fn=fn)
    r1 = p.simulate(b, te, engine="dsed", switch_fn=fn, dt=1e-8)
    a, c = float(r0.rms("i(L)", te / 2, te)), float(r1.rms("i(L)", te / 2, te))
    assert a == pytest.approx(c, rel=1e-6)


def test_ring_1ghz_on_microsecond_rows():
    # 1000 periods per row: the release's quadrature gave up (NaN) and read the resistor
    # 0 W (-100 %); oracle as above (measured -1.4e-10 relative)
    L = 1e-9
    Cc = 1.0 / ((2 * math.pi * 1e9) ** 2 * L)
    b, fn = _half_bridge_rlc(0.01, L, Cc, 1e-5)
    P = 2 * 0.5 * Cc * 100.0 * 0.01 / (0.01 + RON) / 1e-5
    r = p.simulate(b, 1e-4, engine="dsed", switch_fn=fn, dt=1e-6)
    assert float(r.avg("p(R)", 5e-5, 1e-4)) == pytest.approx(P, rel=1e-6)


def test_closed_form_agrees_with_resolved_quadrature():
    # an RC charge resolved by Gauss-Legendre pieces (tau = 1 ms against 1 us rows): the
    # closed form and the quadrature (a product with the constant 1, which keeps the
    # pieces) agree to rounding (measured 3e-16; a wrong mode term reads 1e-3 and more)
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 10.0)
    b.add_resistor("R", "vin", "a", 1e3)
    b.add_capacitor("C", "a", "gnd", 1e-6)
    r = p.simulate(b, 1e-4, engine="dsed", dt=1e-6)
    ncol = r.states.shape[1]
    forms = [[(c, 1.0)] for c in range(ncol)] + [[(-1, 1.0)]]
    prods = [[a, c] for a in range(ncol) for c in range(a, ncol)]
    got = np.asarray(r._interval_sq_fn(forms, prods + [pq + [ncol] for pq in prods])[2])
    cf, gl = got[:, :len(prods)], got[:, len(prods):]
    assert np.isfinite(cf).all()
    scale = np.abs(gl).max()
    assert np.abs(cf - gl).max() <= 1e-12 * scale


def test_reading_cache_bounded_and_freed(monkeypatch):
    from pulsim import _dsed_dispatch as dd
    monkeypatch.setattr(dd, "_QUAD_CACHE_BYTES", 0)
    b, fn, te, _ = _ring_q500()
    r = p.simulate(b, te / 4, engine="dsed", switch_fn=fn, dt=1e-6)
    for nm in ("R", "L", "SH", "SL", "Vin"):
        r.avg(f"p({nm})")
        r.rms(f"p({nm})")
    cache = r._dsed_quad_cache
    assert len([k for k in cache if k != "\0t"]) <= 4
    ref = weakref.ref(r)
    del r
    gc.collect()
    assert ref() is None
