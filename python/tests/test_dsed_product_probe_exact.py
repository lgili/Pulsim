"""engine='dsed' on a grid: the integral of a product of two readings is exact between rows.

Series RLC (5 MHz, Q 10) from rest under 10 V: the integral of v(k)*i(L) is the capacitor's
energy, C v(k)^2 / 2. With output_rtol=0 the run stores two rows (no event), and the row
pieces, which carry each reading's own exact mean and mean square, read the product 5.80x
too large, silently. Both factors are affine in the state inside a row interval, so the
product's mean is exact from the flow's interval means of the two forms' product. A real
miss measures the whole scale (5.8x); the closed form holds to round-off (1e-12 measured).
Any other expression of several readings warns where the rows do not resolve it.
"""
import warnings

import numpy as np
import pulsim as p
import pytest

L, F, Q, TE = 1e-6, 5e6, 10.0, 1.3e-6
C = 1.0 / ((2 * np.pi * F) ** 2 * L)


def _run(**kw):
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "s", "gnd", 10.0)
    b.add_resistor("R", "s", "a", np.sqrt(L / C) / Q)
    b.add_inductor("L", "a", "k", L)
    b.add_capacitor("C", "k", "gnd", C)
    return p.simulate(b, TE, engine="dsed", **kw)


@pytest.mark.parametrize("kw", [dict(output_rtol=0.0), dict(dt=2e-8)])
@pytest.mark.parametrize("probe,sign", [("v(k)*i(L)", 1), ("i(L) * v(k)", 1), ("-v(k)*i(L)", -1)])
def test_product_of_two_readings_is_the_capacitor_energy(kw, probe, sign):
    r = _run(**kw)
    vk = float(np.asarray(r.v("k"))[-1])
    assert float(r.integral(probe, 0, TE)) == pytest.approx(sign * 0.5 * C * vk * vk, rel=1e-6)
    assert float(r.avg(probe, 0, TE)) * TE == pytest.approx(sign * 0.5 * C * vk * vk, rel=1e-6)


def test_window_bounds_inside_a_row_interval():
    a, b = 0.37e-6, 0.81e-6   # both inside the single row interval of output_rtol=0
    # the closed form (underdamped step response from rest): 1.8965239794096895e-09 J
    w0, al = 1.0 / np.sqrt(L * C), np.sqrt(L / C) / Q / (2 * L)
    wd = np.sqrt(w0 * w0 - al * al)

    def v(t):
        return 10.0 * (1 - np.exp(-al * t) * (np.cos(wd * t) + al / wd * np.sin(wd * t)))

    want = 0.5 * C * (v(b) ** 2 - v(a) ** 2)
    got = float(_run(output_rtol=0.0).integral("v(k)*i(L)", a, b))
    assert got == pytest.approx(want, rel=1e-6)


def test_another_expression_the_rows_do_not_resolve_warns():
    r = _run(output_rtol=0.0)
    with pytest.warns(RuntimeWarning, match="do not resolve this expression"):
        r.integral("v(k)*i(L)*i(L)", 0, TE)
    with warnings.catch_warnings():   # exact readings: no warning
        warnings.simplefilter("error")
        for exact in ("v(k)+2*v(a)", "v(k)*2", "v(k)/2", "(v(k)+v(a))", "v(k)*v(k)", "-v(k)*i(L)"):
            r.integral(exact, 0, TE)
        _run(dt=1e-9).integral("v(k)*i(L)*i(L)", 0, TE)   # rows that resolve it: none either
