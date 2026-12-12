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
    50 Hz to the FFT's limit). Reference: the ideal law integrated without pulsim, 2.50 %
    (sawtooth) and 1.61 % (triangle); pulsim reads 2.505 / 1.610 % (pwl), 2.507 / 1.611 %
    (trbdf2). Each run is held within 2 % of its reference, and the triangle is lower."""
    thd = {}
    for c in ("sawtooth", "triangle"):
        r, _ = _vsi(c, 0.0, engine)
        thd[c] = _thd(np.asarray(r.times), np.asarray(r.i("La")))
        ref = _reference_thd(c)
        assert abs(thd[c] / ref - 1) < 0.02, (c, thd[c], ref)
    assert thd["triangle"] < 0.75 * thd["sawtooth"], thd
