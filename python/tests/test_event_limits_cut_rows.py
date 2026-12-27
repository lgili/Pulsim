"""``pulsim.with_event_limits`` at a cut set: the right limit is the state after the cut.

A ``pwl`` right limit at a ``cut_set`` record is stored before the collapse (the cut
inductor current forced through the OFF device): on a push-pull (R_off 1e9) the view read
3.83e9 V on ``v(da)`` where ``engine='dsed'`` stores 24 V. The view now holds the
post-collapse row there (``with_right_limits(cuts=True)``). A ``capacitor_loop`` record
keeps its stored right limit: ``dsed`` stores the same 700 A turn-on spike of a snubbed
boost's diode.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import pulsim as p
from test_switch_state_record import _run, _snubbed_boost


def _push_pull(engine, body=False):
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 24.0)
    k, L = 0.97, 500e-6
    kk = [[1, k, k, k], [k, 1, k, k], [k, k, 1, k], [k, k, k, 1]]
    b.add_multi_winding_transformer("T1", [("vin", "da", L), ("db", "vin", L), ("sa", "gnd", L),
                                           ("gnd", "sb", L)], kk)
    b.add_mosfet("Qa", "da", "gnd", body_diode=body)
    b.add_mosfet("Qb", "db", "gnd", body_diode=body)
    b.add_diode("Da", "sa", "vout", 1e3, 1e-9, V_th=0.7)
    b.add_diode("Db", "sb", "vout", 1e3, 1e-9, V_th=0.7)
    b.add_capacitor("Co", "vout", "gnd", 47e-6)
    b.add_resistor("RL", "vout", "gnd", 10.0)
    n = b.graph.num_switches
    fn = p.make_combined_switch_fn(n, [p.make_pwm_switch_fn(50e3, 0.2, b.switch_index_of("Qa"), n),
                                       p.make_pwm_switch_fn(50e3, 0.2, b.switch_index_of("Qb"), n, 1e-5)])
    kw = {"dt": 1e-7} if engine == "pwl" else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return p.simulate(b, t_end=4e-5, engine=engine, switch_fn=fn, **kw)


@pytest.mark.parametrize("body", [False, True], ids=["no-body-diodes", "body-diodes"])
def test_a_cut_sets_event_row_is_the_state_after_the_cut(body):
    """Each of the 4 cuts' right limits against dsed's: 24.0000238 V (32.1493 V with body
    diodes) on both engines (the collapse row is O(h^2); measured equal to 7 digits). Bound
    rel 1e-3; the stored pre-collapse row read 3.24e9 V (1.62e9 V), 1e8 times off. The
    view's peak too, without body diodes (36.8 V on both; with them a body diode's
    turn-off right limit reads 44.88 V for dsed's 24 V: open, not a cut)."""
    r, d = _push_pull("pwl", body), _push_pull("dsed", body)
    cuts = [rec.t for rec in r.reinit_records if rec.kind == "cut_set"]
    assert len(cuts) == 4
    vp, vd = p.with_event_limits(r), p.with_event_limits(d)
    for node in ("da", "db"):
        tp, xp = np.asarray(vp.times), np.asarray(vp.v(node))
        td, xd = np.asarray(vd.times), np.asarray(vd.v(node))
        for tc in cuts:   # the first row after the left limit at the cut
            jp = int(np.searchsorted(tp, tc, side="right"))
            jd = int(np.searchsorted(td, tc * (1 + 1e-12), side="right"))
            assert xp[jp] == pytest.approx(xd[jd], rel=1e-3), (node, tc)
        if not body:
            assert np.max(np.abs(xp)) == pytest.approx(np.max(np.abs(xd)), rel=1e-3), node


def test_a_capacitor_loop_keeps_its_stored_right_limit():
    """Guard of the cut_set filter: the snubbed boost's 700 A turn-on right limit (100 nF
    across D1) is what dsed stores too; collapsed like a cut it read 20 A."""
    b, pwm, Tp = _snubbed_boost(0.7, 100e-9)
    r = _run(b, 2e-4, "pwl", dt=Tp / 400, switch_fn=pwm)
    d = _run(b, 2e-4, "dsed", switch_fn=pwm)
    mp = np.max(np.asarray(p.with_event_limits(r).i("D1")))
    md = np.max(np.asarray(p.with_event_limits(d).i("D1")))
    assert mp == pytest.approx(md, rel=1e-2) and mp > 600.0
