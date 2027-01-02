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
    assert len([k for k in cache if k not in ("\0t", "\0std", "\0stdsq", "\0map")]) <= 4
    ref = weakref.ref(r)
    del r
    gc.collect()
    assert ref() is None


def test_many_probes_take_one_native_pass():
    # wave 61: the review measured 12 probes 4.5 s where the release took 0.11 s: one native
    # pass per new probe (each walks every row interval). Now the first pass takes every
    # standard reading's product, and avg of p() asks no product of three or four forms.
    b, fn, te, _ = _ring_q500()
    r = p.simulate(b, te / 4, engine="dsed", switch_fn=fn)
    calls = []
    fn0 = r._interval_sq_fn

    def counted(forms, prods, *a):
        calls.append(max(len(pq) for pq in prods))
        return fn0(forms, prods, *a)
    r._interval_sq_fn = counted
    for nm in ("R", "L", "SH", "SL", "Vin"):
        r.avg(f"p({nm})")
        r.rms(f"i({nm})")
    r.rms("v(n)")
    assert len(calls) == 1 and calls[0] == 2


def test_rms_of_every_power_takes_one_pass():
    # wave 61b: one pass per rms of a p() (its products of three and four forms) made the
    # battery's llc read 55 s where the release took 3.6 s; the first takes every device's
    # power and square products
    b, fn, te, _ = _ring_q500()
    r = p.simulate(b, te / 4, engine="dsed", switch_fn=fn)
    calls = []
    fn0 = r._interval_sq_fn

    def counted(forms, prods, *a):
        calls.append(max(len(pq) for pq in prods))
        return fn0(forms, prods, *a)
    r._interval_sq_fn = counted
    for nm in ("R", "L", "SH", "SL", "Vin"):
        r.rms(f"p({nm})")
    assert calls == [4]


@pytest.mark.parametrize("periods", [0.3, 3.0, 100.0])
def test_rms_of_power_matches_its_closed_form(periods):
    # mean of p(R)^2 = R^2 i^4 on a free RLC (zeta 0.3): i = K (e^{l1 t} - e^{l2 t}),
    # i^4 a sum of five exponentials. 0.3 and 3 periods per row take the modal
    # Gauss-Legendre panels, 100 the multiplied-out closed form (measured ~1e-15)
    b, x0, R, Cc = _free_rlc(0.3)
    L = 1e-6
    a, w2 = R / (2 * L), 1.0 / (L * Cc)
    d = np.sqrt(complex(a * a - w2))
    l1, l2 = -a + d, -a - d
    h = periods * 2 * math.pi / abs(d.imag)
    T = 4 * h
    r = p.simulate(b, T, engine="dsed", initial_state=x0, dt=h)
    K = 10.0 / (L * (l1 - l2))
    i4 = sum(math.comb(4, k) * (-1) ** k * np.expm1(((4 - k) * l1 + k * l2) * T)
             / ((4 - k) * l1 + k * l2) for k in range(5))
    exact = math.sqrt((K ** 4 * i4).real * R * R / T)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert float(r.rms("p(R)")) == pytest.approx(exact, rel=1e-9)


def _free_rlc(zeta):
    L = 1e-6
    Cc = 1.0 / ((2 * math.pi * 1e6) ** 2 * L)
    R = 2 * zeta * math.sqrt(L / Cc)
    b = p.CircuitBuilder()
    b.add_capacitor("C", "n", "gnd", Cc)
    b.add_inductor("L", "n", "m", L)
    b.add_resistor("R", "m", "gnd", R)
    x0 = np.zeros(len(b.state_var_names()))
    x0[b.state_var_names().index("V(n)")] = 10.0
    return b, x0, R, Cc


@pytest.mark.parametrize("zeta,wh", [(0.3, 2 * math.pi * 1e3), (3.0, 2 * math.pi * 1e5),
                                     (0.1, 2 * math.pi * 1e3)])
def test_decay_inside_one_row_reads_its_energy(zeta, wh):
    # i(R) starts at 0 and has died by the row's middle: all three sampled points of the form
    # vanish, and the fit check (scaled by them) handed the row to the quadrature. Review:
    # -100 % with a warning (zeta 0.3, 1000 periods per row), -5.8e-4 silently (zeta 3).
    # Energy identity R * int i^2 = C V^2 / 2 (closed form: measured within 1e-15).
    # zeta 0.1: the stored rows after the first hold round-off (1e-42 .. 1e-300 A); the
    # landing check, scaled by those rows alone, left them NaN and warned (wave 61b)
    b, x0, R, Cc = _free_rlc(zeta)
    h = wh / (2 * math.pi * 1e6)
    r = p.simulate(b, 4 * h, engine="dsed", initial_state=x0, dt=h)
    E = 0.5 * Cc * 100.0
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert float(r.avg("p(R)")) * 4 * h == pytest.approx(E, rel=1e-6)
        assert float(r.rms("i(R)")) ** 2 * R * 4 * h == pytest.approx(E, rel=1e-6)


def _step_rlc_oracle(t, R, L, Cc):
    """v(n), i(L) of 10 V switched onto a series RLC (C empty) at t = 0."""
    a = R / (2 * L)
    wd = math.sqrt(1.0 / (L * Cc) - a * a)
    e = np.exp(-a * t)
    v = 10.0 * (1.0 - e * (np.cos(wd * t) + a / wd * np.sin(wd * t)))
    i = 10.0 / (wd * L) * e * np.sin(wd * t)
    return v, i


@pytest.mark.parametrize("kw", [{"dt": 1e-6}, {"output_rtol": 0.0}, {}])
@pytest.mark.parametrize("win", [(0.25e-6, 0.65e-6), (0.37e-6, 3.71e-6), (1.13e-6, 9.4e-6)])
def test_window_bound_inside_a_row_reads_the_flow(kw, win):
    # a 10 MHz ring (Q = 50) on rows ~10 periods apart: a window bound inside a row interval
    # was read from the row pieces' shape (review: a Q = 500 ring's window inside one row
    # 11.9 V for 10.0 V, worse than the release's 11.3 V). Oracle: the closed form,
    # integrated by Simpson on 400 001 points (error < 1e-12 of the reading)
    L = 1e-6
    Cc = 1.0 / ((2 * math.pi * 1e7) ** 2 * L)
    R = 2 * math.pi * 1e7 * L / 50
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 10.0)
    b.add_resistor("R", "vin", "m", R)
    b.add_inductor("L", "m", "n", L)
    b.add_capacitor("C", "n", "gnd", Cc)
    r = p.simulate(b, 1e-5, engine="dsed", initial_state=np.zeros(len(b.state_var_names())), **kw)
    a, c = win
    t = np.linspace(a, c, 400001)
    v, i = _step_rlc_oracle(t, R, L, Cc)

    def mean(y):
        w = np.ones(t.size)
        w[1:-1:2], w[2:-1:2] = 4.0, 2.0
        return float((w * y).sum() * (t[1] - t[0]) / 3.0) / (c - a)
    assert float(r.avg("v(n)", a, c)) == pytest.approx(mean(v), rel=1e-6, abs=1e-9)
    assert float(r.rms("i(L)", a, c)) == pytest.approx(math.sqrt(mean(i * i)), rel=1e-6)
    assert float(r.avg("p(R)", a, c)) == pytest.approx(R * mean(i * i), rel=1e-6)
    assert float(r.integral("v(n)", a, c)) == pytest.approx(mean(v) * (c - a), rel=1e-6, abs=1e-15)
    # min / max have no exact-flow form: the window reads the rows, never the flow's
    # moments (a constant 5 V source read 4.196 V, sqrt of a half-filled mean square)
    assert r.minmax("v(vin)", a, c) == pytest.approx((10.0, 10.0), rel=1e-9)
    lo, hi = r.minmax("v(n)")
    wlo, whi = r.minmax("v(n)", a, c)
    tol = 1e-9 * (hi - lo)   # an edge value interpolated between two rows, to round-off
    assert lo - tol <= wlo <= whi <= hi + tol


def test_many_rows_keep_the_standard_products(monkeypatch):
    # wave 65: at 599k rows the 32 MiB bound held 7 of llc's 27 standard products, and 7 of
    # 12 probes paid a full native pass each (49 s; one pass ~6 s). The standard products
    # are now kept up to 8x the bound. Shrunk here so the old bound holds 2 products and
    # the new one 16: the old code took 6 passes for these probes, now 1 (work counted).
    from pulsim import _dsed_dispatch as dd
    b, fn, te, _ = _ring_q500()
    r = p.simulate(b, te / 4, engine="dsed", switch_fn=fn)
    n_std = len(set(dd._standard_products(r)))
    assert 3 <= n_std <= 14
    monkeypatch.setattr(dd, "_QUAD_CACHE_BYTES", 2 * 8 * len(r.times))
    calls = []
    fn0 = r._interval_sq_fn

    def counted(forms, prods, *a):
        calls.append(len(prods))
        return fn0(forms, prods, *a)
    r._interval_sq_fn = counted
    for nm in ("R", "L", "SH", "SL"):
        r.avg(f"p({nm})")
        r.rms(f"i({nm})")
    assert len(calls) == 1
    ref = weakref.ref(r)
    del r
    gc.collect()
    assert ref() is None


def test_interval_means_are_shared_read_only_views():
    # wave 65: each read of res.interval_means copied every mean row (65 MB at 599k rows,
    # read twice per res.avg); now read-only views over the result, freed with it
    b, fn, te, _ = _ring_q500()
    r = p.simulate(b, te / 4, engine="dsed", switch_fn=fn)
    a, c = r.interval_means, r.interval_means
    assert np.shares_memory(a["states"], c["states"]) and np.shares_memory(a["t0"], c["t0"])
    assert not a["states"].flags.writeable and not a["t1"].flags.writeable
    ref = weakref.ref(r)
    del r, a, c
    gc.collect()
    assert ref() is None
