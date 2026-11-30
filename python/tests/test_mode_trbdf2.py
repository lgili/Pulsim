"""add-complementarity-mode-selection 6.3 / 6.4 on trbdf2 (DECISIONS F7 + F9): under
mode_selection='lcp' no zero-time cascade round flips a bit; each event instant is one probe and one
LCP, and the selector releases an ON diode that only pins a gauge island (F9). The 6.2 list and the
bridges agree with the default settle within the default's own integration error against the
trbdf2 rtol 1e-10 references of test_mode_pwl.py."""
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


def _one_lcp(r, inconsistent=0, n_diodes=0):
    # F7: no cascade round flips a bit under 'lcp' (settle rounds 0) and the chatter guard never
    # gives up (mask cycles 0); F9 keeps the floating bridges from pinning their rail's common mode.
    # An instant the check calls inconsistent falls back to the counted settle by sign (F10): it
    # may flip each diode once, so it adds at most n_diodes rounds per such instant.
    ms = r.diagnostics["mode_selection"]
    assert ms["settle_rounds_total"] <= n_diodes * inconsistent and ms["mask_cycles"] == 0
    assert ms["errors"] == 0 and ms["inconsistent"] <= inconsistent and ms["capped"] == 0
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
    _one_lcp(r1)
    _within_default_error(_end(r1, node), _end(r0, node), ref)


@pytest.mark.parametrize("fam,node,ref,tol", BRIDGES, ids=[c[0] for c in BRIDGES])
def test_lcp_bridges_on_trbdf2(fam, node, ref, tol):
    r0 = _run(B.FAMILIES[fam].builder(0.0), 0.2)
    r1 = _run(B.FAMILIES[fam].builder(0.0), 0.2, mode_selection="lcp")
    # three-phase: one DCM-entry instant whose pin current reads -1.4e-7 A on a 1.8e-10 s probe,
    # the C filter's right-hand-side round-off (eps * (C/h) * v ~ 2e-7 A), not a wrong mode (F10);
    # decided at round-off: macOS reads one such instant and its settle flips nothing; Linux
    # runs 4 settle rounds there (CI). The bound is two instants in the run's 121 mask changes,
    # each settled in at most one round per diode (6); the mask sequence and the end value are
    # asserted separately and hold on every platform.
    _one_lcp(r1, inconsistent=2 if fam == "bridge3_cfilter" else 0, n_diodes=6)
    _within_default_error(_end(r1, node), _end(r0, node), ref)


def _masks(r):
    s = np.asarray(r.switch_states)
    return ["".join(str(int(b)) for b in np.ravel(s[i])) for i in range(1, len(s))
            if not np.array_equal(s[i], s[i - 1])]


def _without_pins(seq):
    # drop a mask that is a strict subset of the one before and a strict superset of the one
    # after: a partial turn-off whose last ON diode only pins the floating rail (F9)
    sub = lambda a, b: a != b and all(x <= y for x, y in zip(a, b))  # noqa: E731
    return [m for k, m in enumerate(seq)
            if not (0 < k < len(seq) - 1 and sub(m, seq[k - 1]) and sub(seq[k + 1], m))]


@pytest.mark.parametrize("fam", [c[0] for c in BRIDGES])
def test_lcp_bridges_on_trbdf2_commutate_as_the_default(fam):
    """6.3's bridge cell, by mask changes (commutation_events is not filled alike, DECISIONS F8):
    'lcp' takes the default's sequence of masks, without the default's gauge pins (F9)."""
    r0 = _run(B.FAMILIES[fam].builder(0.0), 0.2)
    r1 = _run(B.FAMILIES[fam].builder(0.0), 0.2, mode_selection="lcp")
    m1 = _masks(r1)
    assert m1 == _without_pins(m1) and m1 == _without_pins(_masks(r0))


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
    ms = _one_lcp(r1)
    # one LCP per instant (F7): the LCP, not a settle, decides the band (2 releases in 0.04 s)
    assert ms["hysteresis_released"] > 0
    _within_default_error(_end(r1, "out"), _end(r0, "out"), 2.345320201)   # trbdf2 rtol 1e-10


def test_lcp_banded_dcm_buck_on_trbdf2_equals_the_default():
    """6.4: V_th = 1e-2: the LCP decides as the settle; the run equals the default within 1e-9."""
    b, fn = _buck(vth=1e-2)
    r0 = _run(b, 400 * T, fn)
    b, fn = _buck(vth=1e-2)
    r1 = _run(b, 400 * T, fn, mode_selection="lcp")
    _one_lcp(r1)
    assert np.asarray(r1.times).shape == np.asarray(r0.times).shape
    assert np.max(np.abs(np.asarray(r1.states) - np.asarray(r0.states))) <= 1e-9
