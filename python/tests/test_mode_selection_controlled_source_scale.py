"""The mode selection's current scale counts a VCCS's g_m and a gyrator's g (2026-12-04).

A sine voltage (1 + 1.001 sin, 100 kHz) through a VCCS (g_m = 1 S) or a gyrator (g = -1 S) is the
only drive of a branch-form ideal diode (R_on = 0, g_off = 1e-9) across 10 nF. Neither source
was in the scale walks (dsed builder_adapter, pwl/mode_ports), so iscale was its 1e-12 A floor:
under mode_selection 'lcp' / 'auto' dsed and trbdf2 'lcp' were refused at t = 0 ("secondary
ray") and pwl (dt = 1e-8, restart) at 2.9e-9 s as an ideal loop. Now every cell runs and takes
the default's 10 (dsed) / 11 (pwl, trbdf2) diode transitions in 50 us.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

import pulsim as p


def _circuit(kind):
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("Vc", "c", "gnd", 1.0, 1.001, 1e5)
    if kind == "vccs":
        b.add_vccs("G", "c", "gnd", "a", "gnd", 1.0)
    else:
        b.add_gyrator("Y", "a", "gnd", "c", "gnd", -1.0)
    b.add_diode("D", "a", "gnd", form="branch", R_on=0.0, g_off=1e-9)
    b.add_capacitor("CD", "a", "gnd", 10e-9, 0.0)
    return b


def _run(kind, engine, mode):
    kw = {"dt": 1e-8, "discontinuity_restart": True} if engine == "pwl" else {}
    if mode:
        kw["mode_selection"] = mode
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return p.simulate(_circuit(kind), 50e-6, engine=engine, **kw)


def _flips(r):
    return int(np.abs(np.diff(np.asarray(r.switch_states)[:, 0].astype(int))).sum())


@pytest.mark.parametrize("kind", ["vccs", "gyrator"])
@pytest.mark.parametrize(("engine", "mode"), [
    ("dsed", "lcp"), ("dsed", "auto"), ("pwl", "lcp"), ("pwl", "auto"), ("trbdf2", "lcp"),
])
def test_a_diode_fed_by_a_controlled_source_alone_runs_under_the_lcp(kind, engine, mode):
    print("pulsim from", p.__file__)
    r = _run(kind, engine, mode)
    ref = _run(kind, engine, None)
    assert _flips(r) == _flips(ref) >= 10
    i = np.asarray(r.i("D"))
    # the source's current is 1 + 1.001 sin <= 2.001 A; a reverse current would be a wrong mode
    assert i.min() >= -1e-6 and i.max() <= 2.1
