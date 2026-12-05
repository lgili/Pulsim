"""TR-BDF2: an ideal diode (R_on = 0) with V_th > 0 turning on across a capacitor.

The OFF diode reaches its threshold with the capacitor at V_th; ON it holds 0 V, so the
turn-on moves C·V_th = 1e-11 C at once (the exact engine's capacitor_loop record). Before
2026-12-04 trbdf2 recorded no impulse and its restart step (SDIRK(2,2), 4e-15 s) carried the
jump: every turn-on row read i(D) = -(2 + 2√2)·C·V_th/h = -1.2071e4 A (39 rows on 400 us)
and the landing's right limit +1.2e4..5e4 A. Now the jump is a record and every row is
physical.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import pulsim as p

sys.path.insert(0, str(Path(__file__).parent))
from test_exact_simple_diode_start import C, _circuit  # noqa: E402

V_TH = 1e-3
T_END = 400e-6


def _run(v_th, engine="trbdf2"):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return p.simulate(_circuit(v_th), T_END, engine=engine)


def test_the_turn_on_onto_the_capacitor_is_a_record_not_a_sample():
    print("pulsim from", p.__file__)
    r = _run(V_TH)
    i = np.asarray(r.i("D"))
    # physical bounds: the source is 1 + 1.001 sin, so |i(D)| <= 2.001 A; the OFF diode's
    # leak is g_off·|v| <= 1e-9·1e-3 (the impulse read -1.2e4 A here before)
    assert i.min() >= -1e-6
    assert i.max() <= 2.1
    sw = np.asarray(r.switch_states)[:, 0].astype(bool)
    v = np.asarray(r.v("a"))
    # ON rows hold the ideal diode's 0 V (the charge-shared state)
    assert np.max(np.abs(v[sw])) <= 1e-9
    # one capacitor_loop record per turn-on after the start, the exact engine's (trbdf2
    # starts OFF and turns on at C·V_th / 1 A = 1e-11 s, recorded too; the exact engine
    # starts ON at t = 0, see test_exact_simple_diode_start)
    rx = _run(V_TH, engine="exact")
    recs = [q for q in r.reinit_records if q.kind == "capacitor_loop"]
    assert len(recs) == 41 and recs[0].t < 1e-9
    recs = recs[1:]
    assert len(rx.reinit_records) == 40
    for q, qx in zip(recs, rx.reinit_records):
        assert list(q.states) == ["CD"]
        # the charge the landing's V_th (+8.3e-9 V landing overshoot) puts through the
        # diode: |λ| = C·v(landing), dW = C·v²/2, within 2e-5 of the exact engine's
        vl = v[q.sample - 1]
        assert abs(q.lambda_) == pytest.approx(C * vl, rel=1e-6, abs=0)
        assert q.dW == pytest.approx(0.5 * C * vl**2, rel=1e-6, abs=0)
        assert abs(q.lambda_) == pytest.approx(abs(qx.lambda_), rel=1e-4, abs=0)
        # located on the same crossing (the landing's resolution is ~1e-15 s; a lost
        # half-period would be 5e-6 s)
        assert abs(q.t - qx.t) <= 1e-9
    # each record's sample ends the step that starts from the jump; the row before it is
    # the landing (left limit, v = V_th), whose right limit is the charge-shared state:
    # v = 0, i(D) = the source's current there (the exact engine's right limit, 3.18e-3 A)
    rli = list(np.asarray(r.right_limit_index))
    rls = np.asarray(r.right_limit_states).reshape(len(rli), -1)
    rlx = np.asarray(rx.right_limit_states).reshape(len(rx.right_limit_index), -1)
    i_on = rlx[1, 1]
    assert 3e-3 < i_on < 3.3e-3
    t = np.asarray(r.times)
    for q in recs:
        land = q.sample - 1
        assert t[land] == q.t
        k = rli.index(land)
        # the landing brackets the crossing (read +8.3e-9 V past V_th); not the jump (1e-3 V)
        assert abs(v[land] - V_TH) <= 1e-7
        assert abs(rls[k, 0]) <= 1e-12
        assert rls[k, 1] == pytest.approx(i_on, rel=1e-3)


def test_a_zero_threshold_turn_on_records_nothing():
    """Control: V_th = 0 crosses where ON holds, so it is consistent (no record)."""
    r = _run(0.0)
    assert len(r.reinit_records) == 0
    i = np.asarray(r.i("D"))
    assert i.min() >= -1e-6 and i.max() <= 2.1
