"""add-complementarity-mode-selection 6.3 / 6.4 on trbdf2, today's truth (DECISIONS F8): under
mode_selection='lcp' each zero-time cascade still settles by sign first (every flipping round is
counted in settle_rounds_total) and the site's LCP decides only where the settle's answer is not
quiet; 6.3 and 6.4 stay open on trbdf2. The 6.2 list and the bridges agree with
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


def _settle_first(r):
    # today's truth (DECISIONS F8): under 'lcp' each zero-time cascade on trbdf2 still settles by
    # sign before the site's LCP, and every flipping round is counted (task 6.3 stays open)
    # (the settle decides most sites, which the LCP then finds quiet; the chatter guard's give-up,
    # trbdf2's mask cycle, is counted and not asserted: boost 1 per run, three-phase bridge 19)
    ms = r.diagnostics["mode_selection"]
    assert ms["settle_rounds_total"] > 0
    assert ms["errors"] == 0 and ms["inconsistent"] == 0 and ms["capped"] == 0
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
    _settle_first(r1)
    _within_default_error(_end(r1, node), _end(r0, node), ref)


@pytest.mark.parametrize("fam,node,ref,tol", BRIDGES, ids=[c[0] for c in BRIDGES])
def test_lcp_bridges_on_trbdf2(fam, node, ref, tol):
    r0 = _run(B.FAMILIES[fam].builder(0.0), 0.2)
    r1 = _run(B.FAMILIES[fam].builder(0.0), 0.2, mode_selection="lcp")
    ms = r1.diagnostics["mode_selection"]
    assert ms["settle_rounds_total"] > 0 and ms["errors"] == 0 and ms["capped"] == 0
    _within_default_error(_end(r1, node), _end(r0, node), ref)


@pytest.mark.xfail(strict=True, reason="6.3 open on trbdf2 (DECISIONS F8): the settle-first 'lcp' "
                   "records 40 / 41 / 134 commutations in 0.2 s against the default's 22 / 24 / 120 "
                   "(three-phase: inconsistent 5, chatter give-ups 19); the one-LCP form of F7 "
                   "chattered on the floating single-phase bridges and was reverted")
@pytest.mark.parametrize("fam", [c[0] for c in BRIDGES])
def test_lcp_bridges_on_trbdf2_commutate_as_the_default(fam):
    r0 = _run(B.FAMILIES[fam].builder(0.0), 0.2)
    r1 = _run(B.FAMILIES[fam].builder(0.0), 0.2, mode_selection="lcp")
    # the count only: commutation_events is not filled alike on both paths (DECISIONS F8)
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
    ms = _settle_first(r1)
    # today the settle decides the band and the LCP finds the site quiet (6.4's trbdf2 cell open)
    assert ms["hysteresis_released"] == 0
    _within_default_error(_end(r1, "out"), _end(r0, "out"), 2.345320201)   # trbdf2 rtol 1e-10


def test_lcp_banded_dcm_buck_on_trbdf2_equals_the_default():
    """6.4: V_th = 1e-2: the LCP decides as the settle; the run equals the default within 1e-9."""
    b, fn = _buck(vth=1e-2)
    r0 = _run(b, 400 * T, fn)
    b, fn = _buck(vth=1e-2)
    r1 = _run(b, 400 * T, fn, mode_selection="lcp")
    _settle_first(r1)
    assert np.asarray(r1.times).shape == np.asarray(r0.times).shape
    assert np.max(np.abs(np.asarray(r1.states) - np.asarray(r0.states))) <= 1e-9
