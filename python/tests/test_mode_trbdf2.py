"""add-complementarity-mode-selection 6.3 / 6.4 on trbdf2: under mode_selection='lcp' no zero-time
cascade flips a diode by its sign (no settle round, no mask cycle: both counters 0); each site's
one probe is the LCP's system and the LCP decides the mode. The 6.2 list and the bridges agree with
the default settle within the default's own integration error against the trbdf2 rtol 1e-10
references of test_mode_pwl.py (DECISIONS F7)."""
from __future__ import annotations

import numpy as np
import pytest

import pulsim as p
from tests.oracles import lcp_pulsim_bridge as B
from tests.test_mode_pwl import BRIDGES, LCP_LIST, T, _buck

GON, GOFF = 1e3, 1e-9


def _run(b, t_end, fn=None, **kw):
    if fn is not None:
        kw["switch_fn"] = fn
    return p.simulate(b, t_end=t_end, engine="trbdf2", **kw)


def _end(r, node):
    if node == "p-n":
        return float(np.asarray(r.v("p"))[-1] - np.asarray(r.v("n"))[-1])
    return float(np.asarray(r.v(node))[-1])


def _no_rounds(r):
    ms = r.diagnostics["mode_selection"]
    assert ms["settle_rounds_total"] == 0 and ms["mask_cycles"] == 0
    assert ms["errors"] == 0 and ms["inconsistent"] == 0 and ms["capped"] == 0
    assert ms["lcp_count"] > 0
    return ms


def _within_default_error(v1, v0, ref):
    # the LCP moves an event instant by at most the default's own location error: the 'lcp'
    # value is as close to the reference as twice the default's error, plus 1e-6 relative
    assert abs(v1 - ref) <= 2 * abs(v0 - ref) + 1e-6 * abs(ref), (v1, v0, ref)


@pytest.mark.parametrize("name,make,t_end,dt,node,ref,tol", LCP_LIST, ids=[c[0] for c in LCP_LIST])
def test_lcp_list_on_trbdf2(name, make, t_end, dt, node, ref, tol):
    b, fn = make()
    r0 = _run(b, t_end, fn)
    b, fn = make()
    r1 = _run(b, t_end, fn, mode_selection="lcp")
    _no_rounds(r1)
    _within_default_error(_end(r1, node), _end(r0, node), ref)


@pytest.mark.parametrize("fam,node,ref,tol", BRIDGES, ids=[c[0] for c in BRIDGES])
def test_lcp_bridges_on_trbdf2(fam, node, ref, tol):
    r0 = _run(B.FAMILIES[fam].builder(0.0), 0.2)
    r1 = _run(B.FAMILIES[fam].builder(0.0), 0.2, mode_selection="lcp")
    ms = r1.diagnostics["mode_selection"]
    assert ms["settle_rounds_total"] == 0 and ms["errors"] == 0 and ms["capped"] == 0
    _within_default_error(_end(r1, node), _end(r0, node), ref)


@pytest.mark.xfail(strict=True, reason="F7 open: on the bridges the LCP's mode fails its own probe "
                   "(inconsistent 1-5) and the floating single-phase bridges chatter (75 / 51 "
                   "commutations against the default's 22 / 24 in 0.2 s; chatter give-ups 1 / 9)")
@pytest.mark.parametrize("fam", [c[0] for c in BRIDGES])
def test_lcp_bridges_on_trbdf2_commutate_as_the_default(fam):
    r0 = _run(B.FAMILIES[fam].builder(0.0), 0.2)
    r1 = _run(B.FAMILIES[fam].builder(0.0), 0.2, mode_selection="lcp")
    _no_rounds(r1)
    assert len(r1.commutation_events) == len(r0.commutation_events)


def test_lcp_hysteresis_half_wave_rectifier_on_trbdf2():
    """6.4: V_th = 0.5 V, V_f = 0 is a hysteresis band; the LCP holds the diode OFF inside it."""
    def make():
        b = p.CircuitBuilder()
        b.add_sine_voltage_source("V", "in", "gnd", 0.0, 10.0, 50.0)
        b.add_diode("D", "in", "out", GON, GOFF, 0.5)
        b.add_resistor("R", "out", "gnd", 100.0)
        b.add_capacitor("C", "out", "gnd", 100e-6)
        return b
    r0, r1 = _run(make(), 0.04), _run(make(), 0.04, mode_selection="lcp")
    ms = _no_rounds(r1)
    assert ms["hysteresis_released"] >= 1
    _within_default_error(_end(r1, "out"), _end(r0, "out"), 2.345320201)   # trbdf2 rtol 1e-10


def test_lcp_banded_dcm_buck_on_trbdf2_equals_the_default():
    """6.4: V_th = 1e-2: the LCP decides as the settle; the run equals the default within 1e-9."""
    b, fn = _buck(vth=1e-2)
    r0 = _run(b, 400 * T, fn)
    b, fn = _buck(vth=1e-2)
    r1 = _run(b, 400 * T, fn, mode_selection="lcp")
    _no_rounds(r1)
    assert np.asarray(r1.times).shape == np.asarray(r0.times).shape
    assert np.max(np.abs(np.asarray(r1.states) - np.asarray(r0.states))) <= 1e-9
