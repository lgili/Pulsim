"""The exact engine's start on a sine current into one ideal diode, under every mode selection.

Before 2026-12-04 the complementarity selection's current scale counted a DC current source
only: with a sine (or pulse, or PWL) current source as the circuit's only current, iscale was its
1e-12 A floor. The selection's port row for the OFF diode, h_e/C = 4e-11 s / 10 nF = 4e-3 Ohm,
is scaled by vscale/iscale = 1e12 to 4e-15, under Lemke's pivot floor (1e-12), and the one-port
LCP w = 4e-3·i − 4e-3 (solution i = 1 A, ON) ended on a "secondary ray": refused at t = 0 under
mode_selection='lcp' / 'auto', and under the default with V_th = 1e-3 (whose guard hands the
start to the same selection: OFF below V_th reaches it ~10 ps in, inside the judge's horizon).
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest
from scipy.optimize import brentq

import pulsim as p

W = 2 * np.pi * 1e5
A = 1.001
C = 10e-9


def _circuit(v_th=0.0):
    b = p.CircuitBuilder()
    b.add_sine_current_source("I1", "a", "gnd", 1.0, A, 1e5)
    kw = {"V_th": v_th} if v_th else {}
    b.add_diode("D", "a", "gnd", form="branch", R_on=0.0, g_off=1e-9, **kw)
    b.add_capacitor("CD", "a", "gnd", C, 0.0)
    return b


def _crossings(t_end, v_th):
    """Turn-off at each zero of 1 + A sin(wt) going negative (the ideal diode holds v = 0 while
    ON); turn-on where the charge it then puts on CD, the integral of 1 + A sin from the
    turn-off, reaches C·V_th (the OFF diode's threshold; the g_off leak, 1e-9 S against
    C·w = 6e-3 S, is left out: it moves a crossing by ~1e-13 s)."""
    out = []
    t_off = (np.pi + np.arcsin(1 / A)) / W
    while t_off < t_end:
        out.append(t_off)
        q = lambda t, a=t_off: (t - a) - A / W * (np.cos(W * t) - np.cos(W * a)) - C * v_th  # noqa: E731
        t_on = brentq(q, t_off + 1e-9, t_off + 5e-6, xtol=1e-22, rtol=1e-15)
        if t_on < t_end:
            out.append(t_on)
        t_off += 1e-5
    return np.asarray(out)


SETTINGS = [
    pytest.param(None, 0.0, id="default"),
    pytest.param("lcp", 0.0, id="lcp"),
    pytest.param("auto", 0.0, id="auto"),
    pytest.param(None, 1e-3, id="default-vth"),
    pytest.param("lcp", 1e-3, id="lcp-vth"),
]


@pytest.mark.parametrize(("mode", "v_th"), SETTINGS)
def test_a_sine_current_into_one_ideal_diode_starts_and_runs_on_the_crossings(mode, v_th):
    print("pulsim from", p.__file__)
    t_end = 400e-6
    kw = {} if mode is None else {"mode_selection": mode}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(_circuit(v_th), t_end, engine="exact", **kw)
    # the start: the source pushes +1 A into the diode, so it conducts from (about) t = 0;
    # with V_th = 1e-3 the OFF diode reaches its threshold at C·V_th / 1 A = 1e-11 s, inside
    # the selection's step h_e = 4e-11 s: ON at t = 0 (the crossing at 1e-11 s is not logged)
    on = np.asarray(r.switch_states)[:, 0].astype(bool)
    assert on[0]
    ev = np.asarray(r.event_times)
    ev = ev[ev > 1e-9]
    ref = _crossings(t_end, v_th)
    assert len(ref) == round(2 * t_end / 1e-5)
    # every crossing located and every event on one, within rel 1e-6 of its time (the
    # engine resolves ~1e-18 s and read <= 4e-16 s here; a lost or extra half-period would
    # be 5e-6 s, 1e4 times the bound at the last crossing)
    near = np.abs(ev[:, None] - ref[None, :]) <= 1e-6 * ref[None, :]
    assert near.any(axis=0).all()
    assert near.any(axis=1).all()
    assert len(ev) - len(ref) <= 1   # a zero-length re-fire (test_exact_located_overshoot)
    i = np.asarray(r.i("D"))
    v = np.asarray(r.v("a"))
    # a mode missed by one selection step would read ~1 A reverse / ~1 V forward
    assert i[on].min() > -1e-6
    assert v[~on].max() < v_th + 1e-6


@pytest.mark.parametrize("mode", ["lcp", "auto"])
@pytest.mark.parametrize("kind", ["pulse", "pwl"])
def test_a_pulse_or_pwl_current_into_one_ideal_diode_starts_on(kind, mode):
    """The pulse and PWL current sources count in the scale too (both refused at t = 0 by the
    same ray before the fix)."""
    print("pulsim from", p.__file__)
    b = p.CircuitBuilder()
    if kind == "pulse":   # 0.2 A baseline, 1.5 A pulses: forward throughout, ON throughout
        b.add_pulse_current_source("I1", "a", "gnd", 0.2, 1.5, t_start=1e-5, pulse_width=2e-5,
                                   period=5e-5, rise_time=1e-6, fall_time=1e-6)
    else:   # 1 A, then a ramp to -1 A: ON, then OFF where the ramp crosses zero (40 us)
        b.add_pwl_current_source("I1", "a", "gnd", [0.0, 2e-5, 6e-5, 1e-4], [1.0, 1.0, -1.0, -1.0])
    b.add_diode("D", "a", "gnd", form="branch", R_on=0.0, g_off=1e-9)
    b.add_capacitor("CD", "a", "gnd", C, 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, 1e-4, engine="exact", mode_selection=mode)
    on = np.asarray(r.switch_states)[:, 0].astype(bool)
    assert on[0]
    assert np.asarray(r.i("D"))[on].min() > -1e-6
    ev = np.asarray(r.event_times)
    if kind == "pulse":
        assert len(ev) == 0
    else:
        assert len(ev) == 1 and abs(ev[0] - 4e-5) <= 1e-6 * 4e-5


@pytest.mark.parametrize("mode", ["lcp", "auto"])
def test_a_start_with_no_consistent_mode_is_still_refused(mode):
    """A planted start with no consistent mode stays refused by the selection: the same sine
    current reversed, into the same diode with 10 nF and -0.1 mOhm across it (not passive).
    The port's companion impedance 1/(C/h_e + 1/R) = 1/(250 S - 1e4 S) is negative and the
    open-circuit port voltage forward-biases the diode, so OFF has a forward gap and ON a
    negative current. (It was refused the same way before the fix: a control.)"""
    print("pulsim from", p.__file__)
    b = p.CircuitBuilder()
    b.add_sine_current_source("I1", "a", "gnd", -1.0, -A, 1e5)
    b.add_diode("D", "a", "gnd", form="branch", R_on=0.0, g_off=1e-9)
    b.add_capacitor("CD", "a", "gnd", C, 0.0)
    b.add_resistor("Rn", "a", "gnd", -1e-4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(p.UnsupportedError) as ei:
            p.simulate(b, 40e-6, engine="exact", mode_selection=mode)
    assert (ei.value.feature, ei.value.device) == ("consistent_mode", "D")
    assert "t = 0.000000000e+00 s" in str(ei.value)
