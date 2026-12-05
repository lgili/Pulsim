"""The stepping engines' mode selection counts sine / pulse / PWL current sources in its scale.

The fixed engines' selection scale (pwl/mode_ports.hpp, used by pwl and trbdf2) counted DC
current sources only, as the exact engine's did before 2026-12-04: on a sine current into one
ideal diode across 10 nF its current scale was the 1e-12 A floor, the port row h/C was scaled by
vscale/iscale = 1e12 under Lemke's pivot floor, and the selection ended on a "secondary ray".
trbdf2 'lcp' was refused at t = 0 (V_th = 0) and at 1.03e-11 s (V_th = 1e-3); pwl 'lcp' / 'auto'
(with the restart the capacitor loop needs) was refused at 2.9e-9 s as an ideal loop.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import pulsim as p

sys.path.insert(0, str(Path(__file__).parent))
from test_exact_simple_diode_start import _circuit, _crossings  # noqa: E402

CASES = [
    pytest.param("trbdf2", "lcp", 0.0, {}, id="trbdf2-lcp"),
    pytest.param("trbdf2", "lcp", 1e-3, {}, id="trbdf2-lcp-vth"),
    pytest.param("pwl", "lcp", 0.0, {"dt": 1e-8, "discontinuity_restart": True}, id="pwl-lcp"),
    pytest.param("pwl", "auto", 1e-3, {"dt": 1e-8, "discontinuity_restart": True},
                 id="pwl-auto-vth"),
]


@pytest.mark.parametrize(("engine", "mode", "v_th", "kw"), CASES)
def test_a_sine_current_into_one_ideal_diode_runs_under_the_lcp_on_the_stepping_engines(
        engine, mode, v_th, kw):
    print("pulsim from", p.__file__)
    t_end = 400e-6
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(_circuit(v_th), t_end, engine=engine, mode_selection=mode, **kw)
    t = np.asarray(r.times)
    on = np.asarray(r.switch_states)[:, 0].astype(bool)
    # the first sample of each new state; the start (ON after the first step, <= 1e-8 s) aside
    tr = t[np.nonzero(np.diff(on.astype(int)))[0] + 1]
    tr = tr[tr >= 1e-7]
    ref = _crossings(t_end, v_th)
    assert len(tr) == len(ref)
    # each transition on its analytic crossing: measured <= 2.0e-9 s (trbdf2) and 7.7e-9 s
    # (pwl, dt = 1e-8); bound 2e-8 s, two pwl steps (a lost or extra half-period: 5e-6 s)
    assert np.abs(tr[:, None] - ref[None, :]).min(axis=1).max() <= 2e-8
    assert on[t >= 1e-7].any() and (~on).any()


@pytest.mark.parametrize(("kind", "engine", "kw"), [
    pytest.param("pwl", "trbdf2", {}, id="pwl-source-trbdf2"),
    pytest.param("pulse", "pwl", {"dt": 1e-8, "discontinuity_restart": True},
                 id="pulse-source-pwl"),
])
def test_pulse_and_pwl_currents_count_in_the_stepping_engines_scale(kind, engine, kw):
    """Refused before (trbdf2: secondary ray at t = 0; pwl: an ideal loop at 2.9e-9 s)."""
    print("pulsim from", p.__file__)
    b = p.CircuitBuilder()
    if kind == "pulse":   # 0.2 A baseline, 1.5 A pulses: ON throughout after the start
        b.add_pulse_current_source("I1", "a", "gnd", 0.2, 1.5, t_start=1e-5, pulse_width=2e-5,
                                   period=5e-5, rise_time=1e-6, fall_time=1e-6)
    else:   # 1 A, then a ramp to -1 A: OFF where it crosses zero (40 us)
        b.add_pwl_current_source("I1", "a", "gnd", [0.0, 2e-5, 6e-5, 1e-4], [1.0, 1.0, -1.0, -1.0])
    b.add_diode("D", "a", "gnd", form="branch", R_on=0.0, g_off=1e-9)
    b.add_capacitor("CD", "a", "gnd", 10e-9, 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, 1e-4, engine=engine, mode_selection="lcp", **kw)
    t = np.asarray(r.times)
    on = np.asarray(r.switch_states)[:, 0].astype(bool)
    tr = t[np.nonzero(np.diff(on.astype(int)))[0] + 1]
    tr = tr[tr >= 1e-7]
    if kind == "pulse":
        assert len(tr) == 0 and on[-1]
    else:   # the first OFF sample: measured 1.0e-8 s after the crossing; bound 5e-8 s (a
        # transition missed by the source's ramp would be ~1e-5 s off)
        assert len(tr) == 1 and abs(tr[0] - 4e-5) <= 5e-8
