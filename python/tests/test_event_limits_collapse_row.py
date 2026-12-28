"""with_event_limits(collapse=True) at a re-initialisation record (pwl): the right limit stays
the state before the record's collapse, and one more row, one ulp later, holds the state
after it. The default view is unchanged (no extra row).

Push-pull, 4 windings, k 0.97, 500 uH, R_off 1 GOhm, 50 kHz, D 0.2, dt 1e-7: at Qa's
opening (4 us) the right limit carries the cut current through R_off, v(da) 3.24e9 V
(pinned by design in test_restart_right_limit.py / test_voltage_sanity.py); after the
collapse v(da) is 24.0000238 V, the value engine='dsed' stores there (measured 2026-12-28;
the pwl row reads 24.00002377). Without the row the next one is the step's end, 1e-7 s later.
"""
import warnings

import numpy as np

import pulsim as p


def _push_pull():
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 24.0)
    k, L = 0.97, 500e-6
    kk = [[1, k, k, k], [k, 1, k, k], [k, k, 1, k], [k, k, k, 1]]
    b.add_multi_winding_transformer(
        "T1", [("vin", "da", L), ("db", "vin", L), ("sa", "gnd", L), ("gnd", "sb", L)], kk)
    b.add_mosfet("Qa", "da", "gnd", body_diode=False)
    b.add_mosfet("Qb", "db", "gnd", body_diode=False)
    b.add_diode("Da", "sa", "vout", 1e3, 1e-9, V_th=0.7)
    b.add_diode("Db", "sb", "vout", 1e3, 1e-9, V_th=0.7)
    b.add_capacitor("Co", "vout", "gnd", 47e-6)
    b.add_resistor("RL", "vout", "gnd", 10.0)
    n = b.graph.num_switches
    fn = p.make_combined_switch_fn(n, [
        p.make_pwm_switch_fn(50e3, 0.2, b.switch_index_of("Qa"), n),
        p.make_pwm_switch_fn(50e3, 0.2, b.switch_index_of("Qb"), n, 1e-5)])
    return b, fn


def _single_cut():
    # S opens the 1 mH inductor's 10 A at 4 us: the cut's right limit drives 10 A
    # through g_off (1e-9 S: ~1e10 V); after the collapse the node sits at the source
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "in", "gnd", 10.0)
    b.add_resistor("R", "in", "p", 1.0)
    b.add_inductor("L", "p", "q", 1e-3, 10.0)
    b.add_switch("S", "q", "gnd", 1e3, 1e-9)
    n = b.graph.num_switches
    return b, p.make_pwm_switch_fn(1e5, 0.4, b.switch_index_of("S"), n)


def _view(b, fn, t_end, collapse):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=t_end, engine="pwl", switch_fn=fn, dt=1e-7)
        return r, p.with_event_limits(r, collapse=collapse), p.with_event_limits(r)


def _peak_and_next(v, node):
    t = np.asarray(v.times)
    x = np.asarray(v.v(node))
    assert np.all(np.diff(t) > 0)
    j = int(np.argmax(np.abs(x)))
    return t, x, j


def test_a_push_pull_cut_shows_the_post_collapse_row_on_request():
    b, fn = _push_pull()
    r, v, v0 = _view(b, fn, 1e-5, True)
    t, da, j = _peak_and_next(v, "da")
    assert abs(t[j] - 4e-6) < 1e-12
    assert da[j] > 1e9   # the pre-collapse right limit, kept
    # the next row is the same instant (a few ulps), after the collapse: dsed's value
    assert t[j + 1] - t[j] < 1e-18
    assert abs(da[j + 1] - 24.0000238) < 1e-6 * 24.0
    # the default view keeps its rows: the next one is the step's end
    t0, _, j0 = _peak_and_next(v0, "da")
    assert t0[j0 + 1] - t0[j0] > 0.5e-7
    assert len(v.times) > len(v0.times)
    assert np.max(np.abs(np.asarray(r.v("da")))) < 100.0   # stored samples untouched


def test_a_single_inductor_cut_shows_the_post_collapse_row_on_request():
    b, fn = _single_cut()
    _, v, v0 = _view(b, fn, 6e-6, True)
    t, q, j = _peak_and_next(v, "q")
    assert abs(q[j]) > 1e6                     # the cut current through g_off
    assert t[j + 1] - t[j] < 1e-18
    assert abs(q[j + 1] - 10.0) < 1e-3 * 10.0  # after the collapse: L carries ~0, q at V
    t0, _, j0 = _peak_and_next(v0, "q")
    assert t0[j0 + 1] - t0[j0] > 0.5e-7
