"""Centre-aligned (triangle) carrier for the SPWM schedules.

`make_spwm_pair_fn` and `make_three_phase_spwm_fn` modulate a sawtooth (trailing edge,
the outgoing switch turns off `dead_time` early). That law decides the VSI's low/high
freewheel-diode split, about 1.08 on an R-L load (review 2026-12-11r M3), which a
centre-aligned modulator does not show. `carrier="triangle"` gives the centre-aligned law:
HS nominally on for |u - 1/2| < duty/2, the dead time carved half each side of both edges.
`carrier="sawtooth"` stays the default.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

import pulsim as p

FC, FM, M, T = 1e4, 50.0, 0.8, 1e-4


def _masks(fn, ts, n):
    return [tuple(bool(fn(t).get(i)) for i in range(n)) for t in ts]


def test_the_default_carrier_is_the_sawtooth_and_an_unknown_one_is_refused():
    legs = p.ThreePhaseLegIndices(0, 1, 2, 3, 4, 5)
    ts = np.linspace(0.0, 2e-3, 4001) + 1.234e-9
    a = p.make_three_phase_spwm_fn(FC, FM, M, legs, 6, 1e-6)
    b = p.make_three_phase_spwm_fn(FC, FM, M, legs, 6, 1e-6, carrier="sawtooth")
    assert _masks(a, ts, 6) == _masks(b, ts, 6)
    assert all(a.next_edge_after(t) == b.next_edge_after(t) for t in ts[:200])
    with pytest.raises(ValueError, match="'sawtooth' or 'triangle'"):
        p.make_spwm_pair_fn(FC, FM, M, 0, 1, 2, 1e-6, carrier="centre")


def _tri_law(t, td, phase_shift=0.0, m=M):
    """The triangle law written out independently: (hs, ls) at t."""
    u = (t / T) % 1.0
    duty = 0.5 + 0.5 * max(-1.0, min(1.0, m * math.sin(2 * math.pi * FM * t - phase_shift)))
    h = 0.5 * td / T
    return (abs(u - 0.5) < 0.5 * duty - h,
            u < 0.5 - 0.5 * duty - h or u >= 0.5 + 0.5 * duty + h)


@pytest.mark.parametrize("td", [0.0, 1e-6])
def test_triangle_edges_are_the_closed_form_crossings(td):
    """At M = 0 the edges are (k + 1/4 -+ d/2) T and (k + 3/4 -+ d/2) T exactly; at
    M = 0.8 every reported edge satisfies u = 1/2 -+ duty(e)/2 -+ d/2 to round-off, the
    state changes there, and between edges the state is the independent law."""
    sw0 = p.make_spwm_pair_fn(FC, FM, 0.0, 0, 1, 2, td, carrier="triangle")
    d2 = 0.5 * td / T
    want = sorted({(k + c + s * d2) * T for k in range(20) for c in (0.25, 0.75)
                   for s in ((-1, 1) if td else (0,))})
    got, t = [], -1e-9
    while len(got) < len(want):
        e = sw0.next_edge_after(t)
        if _masks(sw0, [e], 2) != _masks(sw0, [t], 2):
            got.append(e)
        t = e
    assert np.allclose(got, want, rtol=0, atol=64 * 2.2e-16 * 2e-3), (got[:4], want[:4])

    sw = p.make_spwm_pair_fn(FC, FM, M, 0, 1, 2, td, carrier="triangle")
    t, n_edges = 0.0, 0
    while t < 0.02:
        e = sw.next_edge_after(t)
        before, at = _masks(sw, [0.5 * (t + e), e], 2)
        assert before == _tri_law(0.5 * (t + e), td), t
        if at != before:
            n_edges += 1
            u = (e / T) % 1.0
            duty = 0.5 + 0.5 * M * math.sin(2 * math.pi * FM * e)
            r = min(abs(u - (0.5 + a * 0.5 * duty + b * d2)) for a in (-1, 1) for b in (-1, 1))
            assert r < 1e-9, (e, r)
            assert not (at[0] and at[1])
        t = e
    assert n_edges == 200 * (4 if td else 2), n_edges


def _vsi(carrier, td, engine):
    b = p.CircuitBuilder()
    b.add_voltage_source("Vdc", "bp", "0", 400.0)
    v = p.add_three_phase_vsi(b, "INV", vdc_pos="bp", vdc_neg="0",
                              out_a="ua", out_b="ub", out_c="uc", V_f=0.7, R_d=0.05)
    for ph in "abc":
        b.add_inductor("L" + ph, "u" + ph, "m" + ph, 5e-3)
        b.add_resistor("R" + ph, "m" + ph, "n", 10.0)
    for d in v.diode_names:
        b.add_probe(f"p({d})")
    fn = p.make_three_phase_spwm_fn(FC, FM, M, p.ThreePhaseLegIndices(*v.switch_indices),
                                    b.graph.num_switches, td, carrier=carrier)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, 0.06, 1e-7 if engine == "pwl" else None, engine=engine, switch_fn=fn)
    return r, v


@pytest.mark.parametrize("engine", ["pwl", "trbdf2"])
@pytest.mark.parametrize("carrier,split,band", [("sawtooth", 1.083, 0.005), ("triangle", 1.000, 0.003)])
def test_the_vsi_diode_split_follows_the_carrier(engine, carrier, split, band):
    """400 V, M 0.8, 10 kHz, 1 us dead time, 10 ohm + 5 mH star: low/high diode loss per
    phase over 20..60 ms. An independent R-L integration of each law gives sawtooth
    1.0847 / 1.0813 / 1.0833 and triangle 1.0004 / 0.9986 / 0.9984 (review 2026-12-11r
    F/f1_split_laws.py, at its own 1e-7 s sampling); measured here 1.0834 / 1.0833 / 1.0834
    and 1.0001 / 0.9999 / 1.0001 on both engines."""
    r, v = _vsi(carrier, 1e-6, engine)
    for k in range(3):
        hi, lo = v.diode_names[2 * k], v.diode_names[2 * k + 1]
        ratio = r.avg(f"p({lo})", 0.02, 0.06) / r.avg(f"p({hi})", 0.02, 0.06)
        assert abs(ratio - split) < band, (k, ratio)


def _reference_thd(carrier, dt=2e-8):
    """Phase-a current THD of the ideal (no dead time) law, integrated without pulsim:
    pole voltages sampled at mid-steps, exact R-L recurrence, star neutral."""
    R, L, V = 10.0, 5e-3, 400.0
    t = (np.arange(int(round(0.06 / dt))) + 0.5) * dt
    u = (t / T) % 1.0
    i = np.zeros(3)
    a = math.exp(-R * dt / L)
    out = np.empty_like(t)
    poles = []
    for leg in range(3):
        duty = 0.5 + 0.5 * M * np.sin(2 * np.pi * FM * t - 2 * np.pi / 3 * leg)
        hs = (u < duty) if carrier == "sawtooth" else (np.abs(u - 0.5) < 0.5 * duty)
        poles.append(V * hs)
    van = poles[0] - (poles[0] + poles[1] + poles[2]) / 3.0
    # i[k+1] = a i[k] + (1 - a) v[k] / R, in chunks so a**-j stays small
    ch, i0 = 50_000, 0.0
    for s in range(0, len(t), ch):
        v = van[s:s + ch]
        j = np.arange(1, len(v) + 1)
        out[s:s + ch] = a ** j * (i0 + np.cumsum(a ** -j * (1 - a) * v / R))
        i0 = out[s + len(v) - 1]
    del i
    tk = (np.arange(len(t)) + 1) * dt
    return _thd(tk, out)


def _thd(t, i):
    n = 2 ** 17
    tu = 0.02 + np.arange(n) * (0.04 / n)     # two whole 50 Hz periods
    X = np.abs(np.fft.rfft(np.interp(tu, t, i)))
    return float(np.sqrt(np.sum(X[4::2] ** 2)) / X[2])


@pytest.mark.parametrize("engine", ["pwl", "trbdf2"])
def test_the_triangle_carrier_lowers_the_current_thd(engine):
    """Same VSI, no dead time: phase-a current THD over 20..60 ms (all harmonics of
    50 Hz to the FFT's limit). Reference: the ideal law integrated without pulsim, 2.50483 %
    (sawtooth) and 1.61047 % (triangle); pulsim reads 2.50504 / 1.61045 % (pwl, +8.3e-5 /
    -1.2e-5 relative), 2.50663 / 1.61094 % (trbdf2, +7.2e-4 / +2.9e-4). Band 2e-3 relative:
    the reference leaves out the device drops (V_f = 0.7 V, R_d, R_on), which move the pole
    voltages by at most V_f / V_dc = 1.75e-3 of the bus, plus the reference's own sampling
    error, 1.7e-4 (its value at dt = 2e-8 against 1e-8 s). The triangle is also lower."""
    thd = {}
    for c in ("sawtooth", "triangle"):
        r, _ = _vsi(c, 0.0, engine)
        thd[c] = _thd(np.asarray(r.times), np.asarray(r.i("La")))
        ref = _reference_thd(c)
        assert abs(thd[c] / ref - 1) < 2e-3, (c, thd[c], ref)
    assert thd["triangle"] < 0.75 * thd["sawtooth"], thd


def _vsi_warned(carrier, integrator=None):
    b = p.CircuitBuilder()
    b.add_voltage_source("Vdc", "bp", "0", 400.0)
    v = p.add_three_phase_vsi(b, "INV", vdc_pos="bp", vdc_neg="0",
                              out_a="ua", out_b="ub", out_c="uc", V_f=0.7, R_d=0.05)
    for ph in "abc":
        b.add_inductor("L" + ph, "u" + ph, "m" + ph, 5e-3)
        b.add_resistor("R" + ph, "m" + ph, "n", 10.0)
    fn = p.make_three_phase_spwm_fn(FC, FM, M, p.ThreePhaseLegIndices(*v.switch_indices),
                                    b.graph.num_switches, 1e-6, carrier=carrier)
    kw = {} if integrator is None else {"integrator": integrator}
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = p.simulate(b, 0.06, engine="trbdf2", switch_fn=fn, **kw)
    vmax = max(float(np.max(np.abs(np.asarray(r.v(n))))) for n in ("ma", "mb", "mc", "n"))
    return r, vmax, [str(x.message) for x in w]


@pytest.mark.parametrize("carrier", ["sawtooth", "triangle"])
def test_the_dead_band_workaround_esdirk43_stays_below_the_bus(carrier):
    """The documented workaround: on integrator='esdirk43' no node of the same VSI goes
    above the bus plus the diode drop by more than the load's own ring (dsed: 557.1 V on
    ma..mc; measured 555 .. 571 V here over the nominal draw and seeds 1..6). Bound 700 V:
    the 87 kV class is a factor 125 above it."""
    _, vmax, _ = _vsi_warned(carrier, "esdirk43")
    assert vmax < 700.0, vmax


@pytest.mark.parametrize("integrator", [None, "esdirk43"])
@pytest.mark.parametrize("carrier", ["sawtooth", "triangle"])
def test_a_dead_band_zero_crossing_keeps_the_star_at_the_pole_mean(carrier, integrator):
    """Equal L and R per phase: KCL at the star gives sum(i_L) = 0, so sum(v_L) = 0 and
    v(n) = (v(ua) + v(ub) + v(uc)) / 3 exactly. trbdf2 stored the star at 1e4..1.9e5 V
    when a phase current crossed zero inside its dead band: a probe-sized stage solve
    (h 2.6e-15..4e-13 s) left a KCL residual r of 1e-9..1e-5 A, which the star, held
    only by its inductors' h/(2L), turns into r·2L/(3h). Measured with every probe-sized
    solve refined to 64 eps: |sum i_L| <= 4.0e-11 A, |v(n) - mean| <= 1.02 V on both
    carriers and integrators, nominal draw (before: 1.4e-4 A, 1.9e5 V, 53 / 30 233 rows
    > 10 V off). Bound: at most 4 rows 10 V off. Two FUZZ_SEED draws of 0..60 (34, 44)
    still store 2 rows (1.2e6 V on seed 34, at a 6.9e-14 s step after a gate edge, its
    refinement rejected: h/(2L) = 7e-12 S is below eps of the legs' conductances, so the
    solve cannot fix the star's common mode; docs/known-limitations.md)."""
    r, _, _ = _vsi_warned(carrier, integrator)
    mean_u = sum(np.asarray(r.v(x)) for x in ("ua", "ub", "uc")) / 3.0
    off = np.abs(np.asarray(r.v("n")) - mean_u) > 10.0
    assert int(off.sum()) <= 4, (int(off.sum()), float(np.max(np.abs(np.asarray(r.v("n"))))))
